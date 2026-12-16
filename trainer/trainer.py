import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torchvision.utils import make_grid
from base import BaseTrainer
from model.model import MultiScaleDiscriminator, MultiScaleSpecDiscriminator
from model.discriminators import HybridDiscriminator
from model.loss import discriminator_loss, generator_adversarial_loss, feature_matching_loss


class SpecVaeTrainer(BaseTrainer):
    """
    Trainer class

    Note:
        Inherited from BaseTrainer.
    """
    def __init__(self, model, loss, metrics, optimizer, config,
                 data_loader, valid_data_loader=None, lr_scheduler=None):
        super(SpecVaeTrainer, self).__init__(model, loss, metrics, optimizer, config)
        self.config = config
        self.data_loader = data_loader
        self.valid_data_loader = valid_data_loader
        self.do_validation = self.valid_data_loader is not None
        self.lr_scheduler = lr_scheduler
        self.log_step = int(np.sqrt(data_loader.batch_size))

    def _eval_metrics(self, output, target):
        acc_metrics = np.zeros(len(self.metrics))
        for i, metric in enumerate(self.metrics):
            acc_metrics[i] += metric(output, target)
            self.writer.add_scalar('{}'.format(metric.__name__), acc_metrics[i])
        return acc_metrics

    def _reshape(self, x):
        n_freqBand, n_contextWin = x.size(2), x.size(3)
        return x.view(-1, 1, n_freqBand, n_contextWin)

    def _forward_and_computeLoss(self, x, target):
        x_recon, mu, logvar, z = self.model(x)
        loss_recon, loss_kl = self.loss(mu, logvar, x_recon, target.squeeze(1))
        loss = loss_recon + 0.1 * loss_kl
        return loss, loss_recon, loss_kl

    def _train_epoch(self, epoch):
        """
        Training logic for an epoch

        :param epoch: Current training epoch.
        :return: A log that contains all information you want to save.

        Note:
            If you have additional information to record, for example:
                > additional_log = {"x": x, "y": y}
            merge it with log before return. i.e.
                > log = {**log, **additional_log}
                > return log

            The metrics in log must have the key 'metrics'.
        """
        self.model.train()

        total_loss = 0
        total_recon = 0
        total_kl = 0
        # total_metrics = np.zeros(len(self.metrics))
        for batch_idx, (data_idx, label, data) in enumerate(self.data_loader):
            x = data.type('torch.FloatTensor').to(self.device)
            x = self._reshape(x)

            self.optimizer.zero_grad()
            loss, loss_recon, loss_kl = self._forward_and_computeLoss(x, x)
            loss.backward()
            self.optimizer.step()

            self.writer.set_step((epoch - 1) * len(self.data_loader) + batch_idx)
            self.writer.add_scalar('loss', loss.item())
            total_loss += loss.item()
            total_recon += loss_recon.item()
            total_kl += loss_kl.item()
            # total_metrics += self._eval_metrics(output, target)

            if batch_idx % self.log_step == 0:
                self.logger.debug('Train Epoch: {} [{}/{} ({:.0f}%)] Loss: {:.6f}'.format(
                    epoch,
                    batch_idx * self.data_loader.batch_size,
                    self.data_loader.n_samples,
                    100.0 * batch_idx / len(self.data_loader),
                    loss.item()))
                # TODO: visualize input/reconstructed spectrograms in TensorBoard
                # self.writer.add_image('input', make_grid(data.cpu(), nrow=8, normalize=True))

        log = {
            'loss': total_loss / len(self.data_loader),
            'loss_recon': total_recon / len(self.data_loader),
            'loss_kl': total_kl / len(self.data_loader)
            # 'metrics': (total_metrics / len(self.data_loader)).tolist()
        }

        if self.do_validation:
            val_log = self._valid_epoch(epoch)
            log = {**log, **val_log}

        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        return log

    def _valid_epoch(self, epoch):
        """
        Validate after training an epoch

        :return: A log that contains information about validation

        Note:
            The validation metrics in log must have the key 'val_metrics'.
        """
        self.model.eval()
        total_val_loss = 0
        total_val_recon = 0
        total_val_kl = 0
        # total_val_metrics = np.zeros(len(self.metrics))
        with torch.no_grad():
            for batch_idx, (data_idx, label, data) in enumerate(self.valid_data_loader):
                x = data.type('torch.FloatTensor').to(self.device)
                x = self._reshape(x)

                loss, loss_recon, loss_kl = self._forward_and_computeLoss(x, x)

                self.writer.set_step((epoch - 1) * len(self.valid_data_loader) + batch_idx, 'valid')
                self.writer.add_scalar('loss', loss.item())
                total_val_loss += loss.item()
                total_val_recon += loss_recon.item()
                total_val_kl += loss_kl.item()
                # total_val_metrics += self._eval_metrics(output, target)
                # self.writer.add_image('input', make_grid(data.cpu(), nrow=8, normalize=True))

        # add histogram of model parameters to the tensorboard
        for name, p in self.model.named_parameters():
            self.writer.add_histogram(name, p, bins='auto')

        return {
            'val_loss': total_val_loss / len(self.valid_data_loader),
            'val_loss_recon': total_val_recon / len(self.valid_data_loader),
            'val_loss_kl': total_val_kl / len(self.valid_data_loader)
            # 'val_metrics': (total_val_metrics / len(self.valid_data_loader)).tolist()
        }


class RawAudioVaeTrainer(BaseTrainer):
    """Trainer for RawAudioVAE. Input data is (B, 1, T) waveform chunks."""

    def __init__(self, model, loss, metrics, optimizer, config,
                 data_loader, valid_data_loader=None, lr_scheduler=None):
        super().__init__(model, loss, metrics, optimizer, config)
        self.data_loader       = data_loader
        self.valid_data_loader = valid_data_loader
        self.do_validation     = valid_data_loader is not None
        self.lr_scheduler      = lr_scheduler
        self.log_step          = int(np.sqrt(data_loader.batch_size))
        cfg = config['trainer']
        self.beta_max    = cfg.get('beta_max',    0.05)
        self.beta_warmup = cfg.get('beta_warmup', 100)
        self.free_bits   = cfg.get('free_bits',   0.25)

    def _beta(self, epoch):
        """Linear KL warmup: 0 → beta_max over beta_warmup epochs."""
        return min(epoch / self.beta_warmup, 1.0) * self.beta_max

    def _forward_and_computeLoss(self, x, epoch):
        y_hat, mu, logvar, z = self.model(x)
        loss_recon, loss_kl  = self.loss(x, y_hat, mu, logvar, free_bits=self.free_bits)
        loss = loss_recon + self._beta(epoch) * loss_kl
        return loss, loss_recon, loss_kl

    def _train_epoch(self, epoch):
        self.model.train()
        total_loss, total_recon, total_kl = 0, 0, 0

        for batch_idx, (data_idx, label, data) in enumerate(self.data_loader):
            x = data.float().to(self.device)
            self.optimizer.zero_grad()
            loss, loss_recon, loss_kl = self._forward_and_computeLoss(x, epoch)
            loss.backward()
            self.optimizer.step()

            self.writer.set_step((epoch - 1) * len(self.data_loader) + batch_idx)
            self.writer.add_scalar('loss', loss.item())
            total_loss  += loss.item()
            total_recon += loss_recon.item()
            total_kl    += loss_kl.item()

            if batch_idx % self.log_step == 0:
                self.logger.debug(
                    'Train Epoch: {} [{}/{} ({:.0f}%)] Loss: {:.6f}'.format(
                        epoch,
                        batch_idx * self.data_loader.batch_size,
                        self.data_loader.n_samples,
                        100.0 * batch_idx / len(self.data_loader),
                        loss.item()))

        log = {
            'loss':       total_loss  / len(self.data_loader),
            'loss_recon': total_recon / len(self.data_loader),
            'loss_kl':    total_kl    / len(self.data_loader),
            'beta':       self._beta(epoch),
        }
        if self.do_validation:
            log = {**log, **self._valid_epoch(epoch)}
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        return log

    def _valid_epoch(self, epoch):
        self.model.eval()
        total_val_loss, total_val_recon, total_val_kl = 0, 0, 0

        with torch.no_grad():
            for batch_idx, (data_idx, label, data) in enumerate(self.valid_data_loader):
                x    = data.float().to(self.device)
                _, loss_recon, loss_kl = self._forward_and_computeLoss(x, epoch)
                # Use fixed beta_max for validation so val_loss is a consistent
                # epoch-independent metric for checkpoint selection.
                loss = loss_recon + self.beta_max * loss_kl
                self.writer.set_step(
                    (epoch - 1) * len(self.valid_data_loader) + batch_idx, 'valid')
                self.writer.add_scalar('loss', loss.item())
                total_val_loss  += loss.item()
                total_val_recon += loss_recon.item()
                total_val_kl    += loss_kl.item()

        if epoch % 5 == 0:
            for name, p in self.model.named_parameters():
                self.writer.add_histogram(name, p, bins='auto')

        return {
            'val_loss':       total_val_loss  / len(self.valid_data_loader),
            'val_loss_recon': total_val_recon / len(self.valid_data_loader),
            'val_loss_kl':    total_val_kl    / len(self.valid_data_loader),
        }


class RawAudioVaeAdversarialTrainer(BaseTrainer):
    """VAE-GAN trainer for RawAudioVAE + MultiScaleDiscriminator.

    The discriminator and its optimizer are created internally.
    Adversarial loss is phased in after `adv_start_epoch` so the VAE
    can first learn a reasonable reconstruction before the disc is introduced.

    Per-batch update order:
        1. Forward VAE → y_hat
        2. Update disc:  hinge loss on disc(x) vs disc(y_hat.detach())
        3. Update VAE:   STFT recon + β·KL + λ_adv·gen_hinge + λ_fm·feat_match
    """

    def __init__(self, model, loss, metrics, optimizer, config,
                 data_loader, valid_data_loader=None, lr_scheduler=None):
        super().__init__(model, loss, metrics, optimizer, config)
        self.data_loader       = data_loader
        self.valid_data_loader = valid_data_loader
        self.do_validation     = valid_data_loader is not None
        self.lr_scheduler      = lr_scheduler
        self.log_step          = int(np.sqrt(data_loader.batch_size))

        # KL annealing + free bits (configurable via config['trainer'])
        cfg_adv = config['trainer']
        self.beta_max    = cfg_adv.get('beta_max',    0.05)
        self.beta_warmup = cfg_adv.get('beta_warmup', 100)
        self.free_bits   = cfg_adv.get('free_bits',   0.25)

        # Max gradient norm for the VAE and the discriminator (None = no clipping).
        # Gradient norms are logged either way, and batches with a non-finite loss
        # or gradient are skipped and counted.
        self.grad_clip   = cfg_adv.get('grad_clip', None)

        # Adversarial hyper-parameters
        self.adv_start_epoch   = cfg_adv.get('adv_start_epoch', 50)
        self.lambda_adv        = cfg_adv.get('lambda_adv', 1.0)
        self.lambda_fm         = cfg_adv.get('lambda_fm', 10.0)
        self.freeze_encoder    = cfg_adv.get('freeze_encoder', False)
        self.disc_update_every = cfg_adv.get('disc_update_every', 2)
        self._encoder_frozen   = False
        self._adv_step         = 0   # counts steps since adversarial phase began

        # R1 penalty on the discriminator: r1_gamma/2 * E||d D(x)/dx||^2 on real hits
        # (D(x) = logits averaged over positions and scales). 0 = off.
        self.r1_gamma = cfg_adv.get('r1_gamma', 0.0)

        # Loss balancer (EnCodec-style, gradients w.r.t. the output waveform), with the
        # recon gradient as the reference so beta keeps its meaning. It only caps: the
        # adversarial / FM weight is min(lambda, balance[k] * |g_recon| / |g_k|) (EMA
        # norms), so their gradient never exceeds balance[k] x the recon gradient. Raising
        # weights would amplify a fresh discriminator's near-zero gradients ~1e5-fold.
        # e.g. {"adv": 0.02, "fm": 0.02}. None = off.
        # balance_mode "target" sets the weight to balance[k] * |g_recon| / |g_k| instead
        # (lambda ignored), so each term's gradient is that fraction of the recon one,
        # ramped in over balance_warmup adversarial steps; |g_recon| is the smaller and
        # |g_k| the larger of the EMA and this step's norm, so the target is a ceiling. On
        # v2/v3 the plain lambdas gave adv and FM each only 0.1-0.8% of the recon gradient.
        self.balance       = cfg_adv.get('balance', None)
        self.balance_decay = cfg_adv.get('balance_decay', 0.999)
        self.balance_mode  = cfg_adv.get('balance_mode', 'cap')
        self.balance_warmup = cfg_adv.get('balance_warmup', 0)
        assert self.balance_mode in ('cap', 'target'), self.balance_mode
        self._bal_ema      = {}

        # Discriminator (created here so it isn't exposed to train.py)
        disc_type     = cfg_adv.get('discriminator', 'waveform')
        disc_capacity = cfg_adv.get('disc_capacity', 8)
        gen_lr        = self.config['optimizer']['args']['lr']
        disc_lr       = cfg_adv.get('disc_lr', gen_lr / 10.0)

        if disc_type == 'spectrogram':
            self.disc = MultiScaleSpecDiscriminator().to(self.device)
        elif disc_type == 'hybrid':      # e.g. disc_args {"parts": ["msd", "mpd", "stft"]}
            self.disc = HybridDiscriminator(msd_capacity=disc_capacity,
                                            **cfg_adv.get('disc_args', {})).to(self.device)
        else:
            self.disc = MultiScaleDiscriminator(capacity=disc_capacity).to(self.device)
        self.disc_optimizer = torch.optim.Adam(
            self.disc.parameters(), lr=disc_lr, betas=(0.5, 0.9)
        )
        self.logger.info(
            f'Discriminator: type={disc_type}, capacity={disc_capacity}, '
            f'params={sum(p.numel() for p in self.disc.parameters()) / 1e6:.1f}M, '
            f'groups={getattr(self.disc, "groups", None)}, '
            f'balance_mode={self.balance_mode}, balance_warmup={self.balance_warmup}, '
            f'disc_lr={disc_lr:.2e}, update_every={self.disc_update_every}, '
            f'lambda_fm={self.lambda_fm}, r1_gamma={self.r1_gamma}, balance={self.balance}'
        )
        self._restore_extra_state()

    def _extra_checkpoint_state(self):
        state = super()._extra_checkpoint_state()
        state['disc'] = self.disc.state_dict()
        state['disc_optimizer'] = self.disc_optimizer.state_dict()
        state['adv_step'] = self._adv_step
        state['bal_ema'] = self._bal_ema
        return state

    def _restore_extra_state(self):
        ckpt = self._resume_ckpt
        if ckpt is not None:
            if 'disc' in ckpt:
                self.disc.load_state_dict(ckpt['disc'])
                self.disc_optimizer.load_state_dict(ckpt['disc_optimizer'])
                self._adv_step = ckpt.get('adv_step', 0)
                self._bal_ema = ckpt.get('bal_ema', {})
                self.logger.info('Discriminator state restored from checkpoint.')
            elif ckpt['epoch'] >= self.adv_start_epoch:
                self.logger.warning('Checkpoint has no discriminator state; the discriminator '
                                    'restarts from random weights.')
        ft = self._finetune_ckpt
        if ft is not None and self.config['trainer'].get('finetune_modules'):
            self.logger.info('finetune_modules set: the discriminator starts from random weights.')
        elif ft is not None:
            # weights only: the discriminator's optimizer starts fresh, like the VAE's
            parts = getattr(self.disc, 'parts', {})
            if 'disc' in ft and isinstance(self.disc, HybridDiscriminator) \
                    and not any(k.startswith('parts.') for k in ft['disc']):
                # a plain waveform discriminator's weights: into the hybrid's msd part
                if 'msd' in parts:
                    parts['msd'].load_state_dict(ft['disc'])
                    self.logger.info('Waveform discriminator weights from the fine-tune checkpoint '
                                     'loaded into the hybrid msd part; the other parts start fresh.')
                else:
                    self.logger.warning('Fine-tune checkpoint has a waveform discriminator and the '
                                        'hybrid has no msd part; it starts from random weights.')
            elif 'disc' in ft:
                self.disc.load_state_dict(ft['disc'])
                self.logger.info('Discriminator weights taken from the fine-tune checkpoint.')
            else:
                self.logger.warning('Fine-tune checkpoint has no discriminator; it starts '
                                    'from random weights.')
        super()._restore_extra_state()

    def _beta(self, epoch):
        return min(epoch / self.beta_warmup, 1.0) * self.beta_max

    def _maybe_freeze_encoder(self):
        """Freeze encoder weights on first adversarial epoch (if configured)."""
        if self.freeze_encoder and not self._encoder_frozen:
            for name, p in self.model.named_parameters():
                if name.startswith('encoder') or name.startswith('mu_proj') or name.startswith('logvar_proj'):
                    p.requires_grad_(False)
            self._encoder_frozen = True
            self.logger.info('Encoder frozen — adversarial training will only update decoder.')

    def _train_epoch(self, epoch):
        self.model.train()
        self.disc.train()
        use_adv = epoch >= self.adv_start_epoch
        if use_adv or self.freeze_encoder == 'always':      # "always": frozen from epoch 1
            self._maybe_freeze_encoder()

        total_loss = total_recon = total_kl = 0
        total_disc = total_gen_adv = total_fm = 0
        total_r1 = n_disc = 0              # discriminator metrics average over update steps only
        bal_scales = {k: [] for k in (self.balance or {})}
        bal_ratios = {k: [] for k in (self.balance or {})}   # weighted |g_k| / |g_recon|
        groups = getattr(self.disc, 'groups', None)
        disc_by_group = {name: 0.0 for name, _ in (groups or [])}

        # Stability diagnostics, logged once per epoch
        skipped = disc_skipped = n_clipped = 0   # non-finite VAE batches / disc steps; clipped steps
        grad_norms = []                  # VAE grad norm per step, before clipping
        mu_abs_max, logvar_min, logvar_max = 0.0, float('inf'), float('-inf')

        for batch_idx, (data_idx, label, data) in enumerate(self.data_loader):
            x = data.float().to(self.device)

            # ── Forward VAE ──────────────────────────────────────────────
            y_hat, mu, logvar, z = self.model(x)
            loss_recon, loss_kl  = self.loss(x, y_hat, mu, logvar, free_bits=self.free_bits)

            # A non-finite loss must not reach the discriminator or the optimizers.
            if not (torch.isfinite(loss_recon).all() and torch.isfinite(loss_kl).all()):
                skipped += 1
                self._warn_skipped(epoch, batch_idx, skipped, 'non-finite loss')
                continue

            if use_adv:
                self._adv_step += 1
                update_disc = (self._adv_step % self.disc_update_every == 0)

                # ── Update Discriminator (every disc_update_every steps) ───
                if update_disc:
                    x_real     = x.detach().requires_grad_(self.r1_gamma > 0)
                    real_out   = self.disc(x_real)
                    fake_out_d = self.disc(y_hat.detach())
                    loss_disc  = discriminator_loss(real_out, fake_out_d)
                    loss_d_total = loss_disc
                    if self.r1_gamma > 0:
                        d_real = sum(l.mean(dim=tuple(range(1, l.dim()))) for _, l in real_out) / len(real_out)
                        g, = torch.autograd.grad(d_real.sum(), x_real, create_graph=True)
                        r1 = g.pow(2).flatten(1).sum(1).mean()
                        loss_d_total = loss_disc + 0.5 * self.r1_gamma * r1
                        total_r1 += r1.item()

                    self.disc_optimizer.zero_grad()
                    loss_d_total.backward()
                    disc_norm = clip_grad_norm_(self.disc.parameters(),
                                                self.grad_clip or float('inf'))
                    if torch.isfinite(disc_norm):
                        self.disc_optimizer.step()
                    else:
                        disc_skipped += 1
                        self._warn_skipped(epoch, batch_idx, disc_skipped, 'non-finite discriminator gradient')
                    n_disc += 1
                    total_disc += loss_disc.item()
                    if groups:
                        i = 0
                        with torch.no_grad():
                            for name, n_g in groups:
                                disc_by_group[name] += discriminator_loss(
                                    real_out[i:i + n_g], fake_out_d[i:i + n_g]).item()
                                i += n_g

                # ── Adversarial + Feature-Matching losses for VAE ─────────
                # Always compute real_out for FM (no disc update on off-steps).
                real_out     = self.disc(x)
                fake_out_gen = self.disc(y_hat)          # gradients flow to VAE
                loss_gen_adv = generator_adversarial_loss(fake_out_gen)
                loss_fm      = feature_matching_loss(real_out, fake_out_gen)

            # ── Update VAE ───────────────────────────────────────────────
            # RAVE stage 2: encoder frozen → decoder loss = Lgen + S(x,x̂) + LFM
            # (no KL term since encoder params are not being updated)
            beta = self._beta(epoch)
            if use_adv and self._encoder_frozen:
                vae_loss = (loss_recon
                            + self.lambda_adv * loss_gen_adv
                            + self.lambda_fm  * loss_fm)
            elif use_adv:
                vae_loss = (loss_recon
                            + beta * loss_kl
                            + self.lambda_adv * loss_gen_adv
                            + self.lambda_fm  * loss_fm)
            else:
                vae_loss = loss_recon + beta * loss_kl

            self.optimizer.zero_grad()
            step_ok = bool(torch.isfinite(vae_loss))
            if step_ok and use_adv and self.balance:
                kl_term = None if self._encoder_frozen else beta * loss_kl
                scales, ratios = self._balanced_backward(y_hat, loss_recon, kl_term,
                                                         {'adv': loss_gen_adv, 'fm': loss_fm})
                for k, s in scales.items():
                    bal_scales[k].append(s)
                    bal_ratios[k].append(ratios[k])
            elif step_ok:
                vae_loss.backward()
            if step_ok:
                # Returns the norm from before clipping; max_norm=inf only measures it.
                grad_norm = clip_grad_norm_(self.model.parameters(),
                                            self.grad_clip or float('inf'))
                step_ok = bool(torch.isfinite(grad_norm))
            if not step_ok:
                skipped += 1
                self._warn_skipped(epoch, batch_idx, skipped, 'non-finite loss or gradient')
                continue
            self.optimizer.step()

            grad_norm = float(grad_norm)
            grad_norms.append(grad_norm)
            n_clipped  += int(bool(self.grad_clip) and grad_norm > self.grad_clip)
            mu_abs_max  = max(mu_abs_max,  mu.detach().abs().max().item())
            logvar_min  = min(logvar_min,  logvar.detach().min().item())
            logvar_max  = max(logvar_max,  logvar.detach().max().item())

            # ── Logging ──────────────────────────────────────────────────
            step = (epoch - 1) * len(self.data_loader) + batch_idx
            self.writer.set_step(step)
            self.writer.add_scalar('grad_norm',  grad_norm)
            self.writer.add_scalar('loss',       vae_loss.item())
            self.writer.add_scalar('loss_recon', loss_recon.item())
            self.writer.add_scalar('loss_kl',    loss_kl.item())
            if use_adv:
                if update_disc:
                    self.writer.add_scalar('loss_disc', loss_disc.item())
                self.writer.add_scalar('loss_gen_adv', loss_gen_adv.item())
                self.writer.add_scalar('loss_fm',      loss_fm.item())

            total_loss  += vae_loss.item()
            total_recon += loss_recon.item()
            total_kl    += loss_kl.item()
            if use_adv:
                total_gen_adv += loss_gen_adv.item()
                total_fm      += loss_fm.item()

            if batch_idx % self.log_step == 0:
                self.logger.debug(
                    'Train Epoch: {} [{}/{} ({:.0f}%)] Loss: {:.6f}{}'.format(
                        epoch,
                        batch_idx * self.data_loader.batch_size,
                        self.data_loader.n_samples,
                        100.0 * batch_idx / len(self.data_loader),
                        vae_loss.item(),
                        ' [adv ON]' if use_adv else ''))

        n_batches = len(self.data_loader)
        if skipped == n_batches:
            # Weights are already non-finite (or the loss is): nothing is being learned.
            raise RuntimeError(f'Epoch {epoch}: all {n_batches} batches were skipped as non-finite; '
                               'stopping instead of silently training nothing.')
        n = n_batches - skipped          # averages cover the batches that were used
        log = {
            'loss':       total_loss  / n,
            'loss_recon': total_recon / n,
            'loss_kl':    total_kl    / n,
            'beta':       self._beta(epoch),
            'skipped':    skipped,
            'grad_norm_mean': float(np.mean(grad_norms)),
            'grad_norm_max':  max(grad_norms),
            'mu_abs_max': mu_abs_max,
            'logvar_min': logvar_min,
            'logvar_max': logvar_max,
        }
        if self.grad_clip:
            log['clip_frac'] = n_clipped / n
        if use_adv:
            # loss_disc averages the update steps only (before, the skipped steps counted
            # as 0, halving it); disc_steps marks logs written this way.
            log['loss_disc']    = total_disc    / max(n_disc, 1)
            log['disc_steps']   = n_disc
            log['loss_gen_adv'] = total_gen_adv / n
            log['loss_fm']      = total_fm      / n
            log['disc_skipped'] = disc_skipped
            if self.r1_gamma > 0:
                log['r1'] = total_r1 / max(n_disc, 1)
            for k, s in bal_scales.items():
                if s:
                    log[f'bal_{k}_scale'] = float(np.mean(s))
                    log[f'bal_{k}_ratio'] = float(np.mean(bal_ratios[k]))
            for name, v in disc_by_group.items():
                log[f'loss_disc_{name}'] = v / max(n_disc, 1)
        if skipped or disc_skipped:
            self.logger.warning(f'Epoch {epoch}: skipped {skipped}/{n_batches} batches and '
                                f'{disc_skipped} discriminator steps (non-finite values).')

        if self.do_validation:
            log = {**log, **self._valid_epoch(epoch)}
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        return log

    def _balanced_backward(self, y_hat, loss_recon, kl_term, adv_losses):
        """Backward with each adversarial loss weighted by min(lambda_k, balance[k] *
        EMA|g_recon| / EMA|g_k|), gradients at the output waveform. Returns the weights."""
        grads = {'recon': torch.autograd.grad(loss_recon.sum(), y_hat, retain_graph=True)[0]}
        for k in self.balance:
            grads[k] = torch.autograd.grad(adv_losses[k].sum(), y_hat, retain_graph=True)[0]
        d = self.balance_decay
        for k, g in grads.items():
            norm = g.norm().item()
            if np.isfinite(norm):
                self._bal_ema[k] = norm if k not in self._bal_ema else d * self._bal_ema[k] + (1 - d) * norm
        lam = {'adv': self.lambda_adv, 'fm': self.lambda_fm}
        if self.balance_mode == 'target':
            ramp = min(1.0, self._adv_step / self.balance_warmup) if self.balance_warmup else 1.0
            g_rec_ref = min(self._bal_ema['recon'], grads['recon'].norm().item())
            scales = {k: ramp * self.balance[k] * g_rec_ref
                      / max(self._bal_ema[k], grads[k].norm().item(), 1e-12) for k in self.balance}
        else:
            scales = {k: min(lam[k], self.balance[k] * self._bal_ema['recon'] / max(self._bal_ema[k], 1e-12))
                      for k in self.balance}
        g_rec = max(grads['recon'].norm().item(), 1e-12)
        ratios = {k: scales[k] * grads[k].norm().item() / g_rec for k in self.balance}
        total = grads['recon'] + sum(scales[k] * grads[k] for k in self.balance)
        tensors, grad_tensors = [y_hat], [total]
        if kl_term is not None:
            tensors.append(kl_term.sum())
            grad_tensors.append(None)
        torch.autograd.backward(tensors, grad_tensors)
        return scales, ratios

    def _warn_skipped(self, epoch, batch_idx, count, reason):
        if count <= 5:                   # the per-epoch total is logged anyway
            self.logger.warning(f'Epoch {epoch} batch {batch_idx}: skipped, {reason}.')

    def _valid_epoch(self, epoch):
        self.model.eval()
        total_val_loss = total_val_recon = total_val_kl = 0
        kl_dim = 0                       # unclamped KL per latent dim, to watch for collapse

        with torch.no_grad():
            for batch_idx, (data_idx, label, data) in enumerate(self.valid_data_loader):
                x = data.float().to(self.device)
                y_hat, mu, logvar, z = self.model(x)
                loss_recon, loss_kl  = self.loss(x, y_hat, mu, logvar, free_bits=self.free_bits)
                loss = loss_recon + self.beta_max * loss_kl
                kl_dim = kl_dim + (0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar)).mean((0, 2))

                self.writer.set_step(
                    (epoch - 1) * len(self.valid_data_loader) + batch_idx, 'valid')
                self.writer.add_scalar('loss', loss.item())
                total_val_loss  += loss.item()
                total_val_recon += loss_recon.item()
                total_val_kl    += loss_kl.item()

        n = len(self.valid_data_loader)
        kl_dim = (kl_dim / n).cpu()
        if epoch % 10 == 0:
            for name, p in self.model.named_parameters():
                self.writer.add_histogram(name, p, bins='auto')
            for d, v in enumerate(kl_dim.tolist()):
                self.writer.add_scalar(f'kl_dim/{d:02d}', v)
        top2 = kl_dim.sort(descending=True).values[:2].sum() / kl_dim.sum().clamp_min(1e-8)
        return {
            'val_loss':       total_val_loss  / n,
            'val_loss_recon': total_val_recon / n,
            'val_loss_kl':    total_val_kl    / n,
            'val_kl_dims':    int((kl_dim > 0.2).sum()),     # dims clearly above free bits
            'val_kl_top2':    float(top2),                   # share of KL in the top 2 dims
        }


class GMVAETrainer(BaseTrainer):
    """
    Trainer class

    Note:
        Inherited from BaseTrainer.
    """
    def __init__(self, model, loss, metrics, optimizer, config,
                 data_loader, valid_data_loader=None, lr_scheduler=None):
        super(GMVAETrainer, self).__init__(model, loss, metrics, optimizer, config)
        self.config = config
        self.data_loader = data_loader
        self.valid_data_loader = valid_data_loader
        self.do_validation = self.valid_data_loader is not None
        self.lr_scheduler = lr_scheduler
        self.log_step = int(np.sqrt(data_loader.batch_size))

    def _eval_metrics(self, output, target):
        acc_metrics = np.zeros(len(self.metrics))
        for i, metric in enumerate(self.metrics):
            acc_metrics[i] += metric(output, target)
            self.writer.add_scalar('{}'.format(metric.__name__), acc_metrics[i])
        return acc_metrics

    def _reshape(self, x):
        # assume dimensions to be [batch_size, n_freqBand, n_contextWin]
        return x.unsqueeze(2)

    def _forward_and_computeLoss(self, x, target):
        x_recon, q_mu, q_logvar, z, logLogit_qy_x, qy_x, y = self.model(x)
        neg_logpx_z, kld_latent, kld_class = self.loss(x_recon, target, logLogit_qy_x, qy_x, q_mu, q_logvar,
                                                        self.model.mu_lookup, self.model.logvar_lookup,
                                                        self.model.n_component)
        loss = neg_logpx_z + kld_latent + kld_class
        return loss, neg_logpx_z, kld_latent, kld_class

    def _train_epoch(self, epoch):
        """
        Training logic for an epoch

        :param epoch: Current training epoch.
        :return: A log that contains all information you want to save.

        Note:
            If you have additional information to record, for example:
                > additional_log = {"x": x, "y": y}
            merge it with log before return. i.e.
                > log = {**log, **additional_log}
                > return log

            The metrics in log must have the key 'metrics'.
        """
        self.model.train()

        total_loss = 0
        total_recon = 0
        total_kld_latent = 0
        total_kld_class = 0
        # total_metrics = np.zeros(len(self.metrics))
        for batch_idx, (data_idx, label, data) in enumerate(self.data_loader):
            x = data.type('torch.FloatTensor').to(self.device)
            # x = self._reshape(x)

            self.optimizer.zero_grad()
            loss, neg_logpx_z, kld_latent, kld_class = self._forward_and_computeLoss(x, x)
            loss.backward()
            self.optimizer.step()

            self.writer.set_step((epoch - 1) * len(self.data_loader) + batch_idx)
            self.writer.add_scalar('loss', loss.item())
            total_loss += loss.item()
            total_recon += neg_logpx_z.item()
            total_kld_latent += kld_latent.item()
            total_kld_class += kld_class.item()
            # total_metrics += self._eval_metrics(output, target)

            if batch_idx % self.log_step == 0:
                self.logger.debug('Train Epoch: {} [{}/{} ({:.0f}%)] Loss: {:.6f}'.format(
                    epoch,
                    batch_idx * self.data_loader.batch_size,
                    self.data_loader.n_samples,
                    100.0 * batch_idx / len(self.data_loader),
                    loss.item()))
                # TODO: visualize input/reconstructed spectrograms in TensorBoard
                # self.writer.add_image('input', make_grid(data.cpu(), nrow=8, normalize=True))

        log = {
            'loss': total_loss / len(self.data_loader),
            'loss_recon': total_recon / len(self.data_loader),
            'loss_kld_latent': total_kld_latent / len(self.data_loader),
            'loss_kld_class': total_kld_class / len(self.data_loader)
            # 'metrics': (total_metrics / len(self.data_loader)).tolist()
        }

        if self.do_validation:
            val_log = self._valid_epoch(epoch)
            log = {**log, **val_log}

        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        return log

    def _valid_epoch(self, epoch):
        """
        Validate after training an epoch

        :return: A log that contains information about validation

        Note:
            The validation metrics in log must have the key 'val_metrics'.
        """
        self.model.eval()
        total_loss = 0
        total_recon = 0
        total_kld_latent = 0
        total_kld_class = 0
        # total_val_metrics = np.zeros(len(self.metrics))
        with torch.no_grad():
            for batch_idx, (data_idx, label, data) in enumerate(self.valid_data_loader):
                x = data.type('torch.FloatTensor').to(self.device)
                # x = self._reshape(x)

                loss, neg_logpx_z, kld_latent, kld_class = self._forward_and_computeLoss(x, x)

                self.writer.set_step((epoch - 1) * len(self.valid_data_loader) + batch_idx, 'valid')
                self.writer.add_scalar('loss', loss.item())
                total_loss += loss.item()
                total_recon += neg_logpx_z.item()
                total_kld_latent += kld_latent.item()
                total_kld_class += kld_class.item()
                # total_val_metrics += self._eval_metrics(output, target)
                # self.writer.add_image('input', make_grid(data.cpu(), nrow=8, normalize=True))

        # add histogram of model parameters to the tensorboard
        for name, p in self.model.named_parameters():
            self.writer.add_histogram(name, p, bins='auto')

        return {
            'val_loss': total_loss / len(self.valid_data_loader),
            'val_loss_recon': total_recon / len(self.valid_data_loader),
            'val_loss_kld_latent': total_kld_latent / len(self.valid_data_loader),
            'val_loss_kld_class': total_kld_class / len(self.valid_data_loader)
            # 'val_metrics': (total_val_metrics / len(self.valid_data_loader)).tolist()
        }
