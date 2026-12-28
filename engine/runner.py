import torch
from tqdm import tqdm
from pathlib import Path
import numpy as np

class Runner:
    def __init__(self, model, optimizer, criterion, metric,
                 train_loader, val_loader, lr_scheduler,
                 hooks, cfg):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.metric = metric
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.lr_scheduler = lr_scheduler
        self.hooks = hooks
        self.cfg = cfg

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)
        self.work_dir = Path(cfg.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

        self.epoch = 0
        self.global_iter = 0
        self.inner_iter = 0
        self.max_epochs = cfg.total_epochs

        if hasattr(cfg, 'steps_per_epoch'):
            self.max_iters_per_epoch = cfg.steps_per_epoch
        else:
            self.max_iters_per_epoch = len(self.train_loader) if self.train_loader is not None else 0

        self.outputs = {}
        self.best_metric = 0.0

    def call_hooks(self, event_name):
        for hook in self.hooks:
            getattr(hook, event_name)(self)

    def train_epoch(self):
        self.model.train()
        progress_bar = tqdm(self.train_loader, total=self.max_iters_per_epoch,
                            desc=f"Train Epoch {self.epoch + 1}/{self.max_epochs}")

        base_lr = self.optimizer.param_groups[0]['lr']

        for i, data_batch in enumerate(progress_bar):
            if i >= self.max_iters_per_epoch:
                break

            self.inner_iter = i
            self.call_hooks('before_iter')

            inputs = data_batch['image'].to(self.device)
            targets = data_batch['target'].to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(inputs)
            loss = self.criterion(logits, targets, epoch_num=self.epoch + 1)
            loss.backward()

            # Gradient clipping
            if hasattr(self.cfg, 'optimizer_config') and self.cfg.optimizer_config:
                gc = self.cfg.optimizer_config.get('grad_clip', {})
                max_norm = gc.get('max_norm') if gc else None
                if max_norm is not None and max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=max_norm)

            self.optimizer.step()

            self.global_iter += 1
            self.outputs['loss'] = loss.item()
            self.outputs['batch_size'] = inputs.size(0)
            self.current_lr = self.optimizer.param_groups[0]['lr']

            self.call_hooks('after_iter')
            progress_bar.set_postfix(loss=loss.item())

    @torch.no_grad()
    def validate_epoch(self):
        self.model.eval()
        self.metric.reset()

        self.call_hooks('before_val_epoch')

        val_losses = []
        progress_bar = tqdm(self.val_loader, desc=f"Validate Epoch {self.epoch + 1}")
        for i, data_batch in enumerate(progress_bar):
            self.inner_iter = i

            inputs = data_batch['image'].to(self.device)
            targets = data_batch['target'].to(self.device)
            logits = self.model(inputs)

            self.outputs['val_batch'] = data_batch
            self.outputs['val_logits'] = logits

            loss = self.criterion(logits, targets)
            val_losses.append(loss.item())
            self.metric.update(logits, data_batch)

            self.call_hooks('after_val_iter')

        eval_results = self.metric.compute()
        eval_results['loss'] = np.mean(val_losses)
        self.outputs['val_metrics'] = eval_results
        print(f"Validation Results: {eval_results}")

        self.call_hooks('after_val_epoch')

    def run(self):
        print("Starting Runner...")
        self.call_hooks('before_run')

        for self.epoch in range(self.max_epochs):
            self.call_hooks('before_epoch')
            self.train_epoch()

            if (self.epoch + 1) % self.cfg.evaluation['interval'] == 0:
                self.validate_epoch()

                checkpoint_path = self.work_dir / f'epoch_{self.epoch + 1}.pth'
                torch.save(self.model.state_dict(), str(checkpoint_path))
                print(f"Checkpoint saved for epoch {self.epoch + 1} to {checkpoint_path}")

                current_f1 = self.outputs.get('val_metrics', {}).get('F1-Score', 0.0)
                if current_f1 > self.best_metric:
                    self.best_metric = current_f1
                    best_model_path = self.work_dir / 'best_model.pth'
                    torch.save(self.model.state_dict(), str(best_model_path))
                    print(f"New best model saved to {best_model_path} with F1-score: {self.best_metric:.4f}")

            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            self.call_hooks('after_epoch')

        self.call_hooks('after_run')
        print(f"\nTraining finished! Best F1-Score: {self.best_metric:.4f}")

    @torch.no_grad()
    def test(self, test_loader=None, checkpoint_path=None, debug_hook=None):
        print(f"Starting Testing Mode...")

        if checkpoint_path is not None:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(checkpoint)
            print(f"Loaded checkpoint from {checkpoint_path}")

        self.model.eval()
        self.metric.reset()

        loader = test_loader if test_loader is not None else self.val_loader

        self.call_hooks('before_test_epoch')
        
        if debug_hook is not None:
            debug_hook.before_test_epoch(self)

        test_losses = []
        progress_bar = tqdm(loader, desc="Testing")

        for i, data_batch in enumerate(progress_bar):
            self.inner_iter = i

            inputs = data_batch['image'].to(self.device)
            targets = data_batch['target'].to(self.device)
            logits = self.model(inputs)

            self.outputs['test_batch'] = data_batch
            self.outputs['test_logits'] = logits

            loss = self.criterion(logits, targets)
            test_losses.append(loss.item())
            self.metric.update(logits, data_batch)

            self.call_hooks('after_test_iter')
            
            if debug_hook is not None:
                debug_hook.after_test_iter(self)

        eval_results = self.metric.compute()
        eval_results['loss'] = np.mean(test_losses)
        self.outputs['test_metrics'] = eval_results

        print("\n" + "=" * 30)
        print(" Final Test Results: ")
        for k, v in eval_results.items():
            print(f"  - {k}: {v:.4f}" if isinstance(v, float) else f"  - {k}: {v}")
        print("=" * 30 + "\n")

        self.call_hooks('after_test_epoch')
        
        if debug_hook is not None:
            debug_hook.after_test_epoch(self)
        
        return eval_results
