import torch
from abc import abstractmethod
from numpy import inf
from logger import WriterTensorboardX


class BaseTrainer:
    """
    Base class for all trainers
    """
    def __init__(self, model, loss, metrics, optimizer, config):
        self.config = config
        self.logger = config.get_logger('trainer', config['trainer']['verbosity'])

        # setup GPU device if available, move model into configured device
        self.device, device_ids = self._prepare_device(config['n_gpu'])
        self.model = model.to(self.device)
        if len(device_ids) > 1:
            self.model = torch.nn.DataParallel(model, device_ids=device_ids)

        self.loss = loss
        self.metrics = metrics
        self.optimizer = optimizer

        cfg_trainer = config['trainer']
        self.epochs = cfg_trainer['epochs']
        self.save_period = cfg_trainer['save_period']
        self.monitor = cfg_trainer.get('monitor', 'off')

        # configuration to monitor model performance and save best
        if self.monitor == 'off':
            self.mnt_mode = 'off'
            self.mnt_best = 0
        else:
            self.mnt_mode, self.mnt_metric = self.monitor.split()
            assert self.mnt_mode in ['min', 'max']

            self.mnt_best = inf if self.mnt_mode == 'min' else -inf
            self.early_stop = cfg_trainer.get('early_stop', inf)

        self.start_epoch = 1

        self.checkpoint_dir = config.save_dir
        # setup visualization writer instance
        self.writer = WriterTensorboardX(config.log_dir, self.logger, cfg_trainer['tensorboardX'])

        self._resume_ckpt = None
        self._finetune_ckpt = None
        if config.resume is not None:
            self._resume_checkpoint(config.resume)
        elif cfg_trainer.get('finetune_from'):
            self._load_finetune(cfg_trainer['finetune_from'])

    def _load_finetune(self, path):
        """Start from a checkpoint's weights only (trainer.finetune_from).

        Unlike resuming, the optimizer, LR scheduler and epoch counter start
        fresh from this config, so the fine-tune gets its own learning rate
        and schedule instead of inheriting a decayed one; KL warmup and
        adv_start_epoch count from epoch 1 too. Subclasses may also take
        extra weights from self._finetune_ckpt (e.g. a discriminator).
        """
        self.logger.info("Fine-tuning from weights in: {} ...".format(path))
        checkpoint = torch.load(str(path), map_location='cpu', weights_only=False)
        modules = self.config['trainer'].get('finetune_modules')
        if modules:
            # only these submodules (state_dict key prefixes, e.g. ["encoder", "mu_proj",
            # "logvar_proj"]); the rest of the model keeps its fresh initialisation
            sd = {k: v for k, v in checkpoint['state_dict'].items()
                  if k.split('.')[0] in modules}
            missing, unexpected = self.model.load_state_dict(sd, strict=False)
            assert not unexpected, unexpected
            loaded = sorted({k.split('.')[0] for k in sd})
            assert loaded == sorted(modules), f'checkpoint has {loaded}, asked for {modules}'
            self.logger.info(f"Loaded only {loaded} ({len(sd)} tensors); "
                             f"{len(missing)} tensors start fresh.")
            self._finetune_ckpt = checkpoint
            return
        if checkpoint['config']['arch'] != self.config['arch']:
            self.logger.warning("Warning: architecture in config differs from the fine-tune "
                                "checkpoint's; loading its weights will likely fail.")
        self.model.load_state_dict(checkpoint['state_dict'])
        self._finetune_ckpt = checkpoint

    @abstractmethod
    def _train_epoch(self, epoch):
        """
        Training logic for an epoch

        :param epoch: Current epoch number
        """
        raise NotImplementedError

    def train(self):
        """
        Full training logic
        """
        if not hasattr(self, 'not_improved_count'):
            self.not_improved_count = 0
        for epoch in range(self.start_epoch, self.epochs + 1):
            result = self._train_epoch(epoch)

            # save logged informations into log dict
            log = {'epoch': epoch}
            for key, value in result.items():
                if key == 'metrics':
                    log.update({mtr.__name__: value[i] for i, mtr in enumerate(self.metrics)})
                elif key == 'val_metrics':
                    log.update({'val_' + mtr.__name__: value[i] for i, mtr in enumerate(self.metrics)})
                else:
                    log[key] = value

            # print logged informations to the screen
            for key, value in log.items():
                self.logger.info('    {:15s}: {}'.format(str(key), value))

            # evaluate model performance according to configured metric, save best checkpoint as model_best
            best = False
            if self.mnt_mode != 'off':
                try:
                    # check whether model performance improved or not, according to specified metric(mnt_metric)
                    improved = (self.mnt_mode == 'min' and log[self.mnt_metric] <= self.mnt_best) or \
                               (self.mnt_mode == 'max' and log[self.mnt_metric] >= self.mnt_best)
                except KeyError:
                    self.logger.warning("Warning: Metric '{}' is not found. "
                                        "Model performance monitoring is disabled.".format(self.mnt_metric))
                    self.mnt_mode = 'off'
                    improved = False
                    self.not_improved_count = 0

                if improved:
                    self.mnt_best = log[self.mnt_metric]
                    self.not_improved_count = 0
                    best = True
                else:
                    self.not_improved_count += 1

                if self.not_improved_count > self.early_stop:
                    self.logger.info("Validation performance didn\'t improve for {} epochs. "
                                     "Training stops.".format(self.early_stop))
                    break

            if epoch % self.save_period == 0 or epoch == self.epochs:
                self._save_checkpoint(epoch, save_best=best)

    def _prepare_device(self, n_gpu_use):
        """
        setup GPU device if available, move model into configured device
        """
        n_gpu = torch.cuda.device_count()
        if n_gpu_use > 0 and n_gpu == 0:
            if torch.backends.mps.is_available():
                self.logger.warning("Warning: No CUDA GPU available, using Apple MPS device.")
                return torch.device('mps'), []
            self.logger.warning("Warning: There\'s no GPU available on this machine,"
                                "training will be performed on CPU.")
            n_gpu_use = 0
        if n_gpu_use > n_gpu:
            self.logger.warning("Warning: The number of GPU\'s configured to use is {}, but only {} are available "
                                "on this machine.".format(n_gpu_use, n_gpu))
            n_gpu_use = n_gpu
        device = torch.device('cuda:0' if n_gpu_use > 0 else 'cpu')
        if device.type == 'cuda':
            torch.set_default_tensor_type('torch.cuda.FloatTensor')
        list_ids = list(range(n_gpu_use))
        return device, list_ids

    def _save_checkpoint(self, epoch, save_best=False):
        """
        Saving checkpoints

        :param epoch: current epoch number
        :param log: logging information of the epoch
        :param save_best: if True, rename the saved checkpoint to 'model_best.pth'
        """
        arch = type(self.model).__name__
        state = {
            'arch': arch,
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'monitor_best': self.mnt_best,
            'not_improved_count': self.not_improved_count,
            'config': self.config
        }
        state.update(self._extra_checkpoint_state())
        filename = str(self.checkpoint_dir / 'checkpoint-epoch{}.pth'.format(epoch))
        torch.save(state, filename)
        self.logger.info("Saving checkpoint: {} ...".format(filename))
        if save_best:
            best_path = str(self.checkpoint_dir / 'model_best.pth')
            torch.save(state, best_path)
            self.logger.info("Saving current best: model_best.pth ...")

    def _resume_checkpoint(self, resume_path):
        """
        Resume from saved checkpoints

        :param resume_path: Checkpoint path to be resumed
        """
        resume_path = str(resume_path)
        self.logger.info("Loading checkpoint: {} ...".format(resume_path))
        checkpoint = torch.load(resume_path, map_location=self.device, weights_only=False)
        self.start_epoch = checkpoint['epoch'] + 1
        self.mnt_best = checkpoint['monitor_best']
        self.not_improved_count = checkpoint.get('not_improved_count', 0)

        # load architecture params from checkpoint.
        if checkpoint['config']['arch'] != self.config['arch']:
            self.logger.warning("Warning: Architecture configuration given in config file is different from that of "
                                "checkpoint. This may yield an exception while state_dict is being loaded.")
        self.model.load_state_dict(checkpoint['state_dict'])

        # load optimizer state from checkpoint only when optimizer type is not changed.
        if checkpoint['config']['optimizer']['type'] != self.config['optimizer']['type']:
            self.logger.warning("Warning: Optimizer type given in config file is different from that of checkpoint. "
                                "Optimizer parameters not being resumed.")
        else:
            self.optimizer.load_state_dict(checkpoint['optimizer'])

        self._resume_ckpt = checkpoint     # for _restore_extra_state()
        self.logger.info("Checkpoint loaded. Resume training from epoch {}".format(self.start_epoch))

    def _extra_checkpoint_state(self):
        """State saved with each checkpoint beyond the model and optimizer.
        Subclasses extend this with objects they own (e.g. a discriminator)."""
        state = {}
        if getattr(self, 'lr_scheduler', None) is not None:
            state['lr_scheduler'] = self.lr_scheduler.state_dict()
        return state

    def _restore_extra_state(self):
        """Restore what _extra_checkpoint_state() saved. Resuming happens in
        BaseTrainer.__init__, before subclasses create their scheduler and other
        objects, so subclasses call this at the end of their own __init__."""
        ckpt = self._resume_ckpt
        if ckpt is None:
            return
        sched = getattr(self, 'lr_scheduler', None)
        if sched is not None:
            if 'lr_scheduler' in ckpt:
                sched.load_state_dict(ckpt['lr_scheduler'])
            else:
                # older checkpoint: the optimizer already holds the decayed lr,
                # so only the epoch count needs to catch up
                sched.last_epoch = ckpt['epoch']
                self.logger.warning("Checkpoint has no lr_scheduler state; "
                                    "continuing its schedule from epoch {}.".format(ckpt['epoch']))
        self._resume_ckpt = None
