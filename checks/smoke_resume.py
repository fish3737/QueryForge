"""Resume regressions; optimizer equivalence additionally runs when torch is installed."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rec_r1.checkpointing import CheckpointBatchSampler, read_resume_record, restore_worker_optimizer, validate_optimizer_layout
from rec_r1.train import build_command


class ResumeChecks(unittest.TestCase):
    def test_mid_epoch_resume_has_the_same_remaining_batches(self):
        sampler = CheckpointBatchSampler(31, 4)
        iterator = iter(sampler)
        consumed = next(iterator) + next(iterator)
        saved = json.loads(json.dumps(sampler.state_dict()))
        uninterrupted = list(iterator)
        resumed = CheckpointBatchSampler(31, 4, state=saved)
        self.assertEqual(list(resumed), uninterrupted)
        self.assertFalse(set(consumed) & {i for batch in uninterrupted for i in batch})
        # Exhausted cursors start the same next epoch after a restart.
        fresh = CheckpointBatchSampler(31, 4, state=resumed.state_dict())
        self.assertEqual(list(fresh), list(resumed))

    def test_bad_sampler_state_is_rejected(self):
        saved = CheckpointBatchSampler(12, 4).state_dict()
        with self.assertRaises(ValueError):
            CheckpointBatchSampler(16, 4, state=saved)
        bad = copy.deepcopy(saved)
        bad['order'][0] = bad['order'][1]
        with self.assertRaises(ValueError):
            CheckpointBatchSampler(12, 4, state=bad)

    def test_actor_and_reference_paths_are_separate(self):
        args = SimpleNamespace(data=Path('/data'), batch_size=4, max_prompt_tokens=1024,
                               model='/saved/actor', reference_model='/original/base',
                               gpus=2, tp=2, rollouts=4, steps=250, save_every=25,
                               keep_checkpoints=1, resume_record=Path('/saved/record.json'),
                               run_dir=Path('/new/run'))
        command = build_command(args)
        self.assertIn('actor_rollout_ref.model.path=/saved/actor', command)
        self.assertIn('+actor_rollout_ref.model.reference_path=/original/base', command)
        self.assertIn('trainer.total_training_steps=250', command)
        self.assertIn('trainer.save_freq=25', command)

    def test_mixed_checkpoint_steps_are_rejected(self):
        record = {'completed_global_steps': 72, 'optimizer_scheduler_worker_rng_files': [
            {'rank': 0, 'scheduler_last_epoch': 72}, {'rank': 1, 'scheduler_last_epoch': 71}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'record.json'
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                read_resume_record(path, verify_files=False)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'torch is not installed locally')
    def test_adam_and_scheduler_resume_matches_uninterrupted_next_update(self):
        import torch
        torch.set_num_threads(1)
        parameter = torch.nn.Parameter(torch.tensor([1., -2., 3.], dtype=torch.float64))
        optimizer = torch.optim.AdamW([parameter], lr=1e-3)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 / (step + 1))
        def update(p, opt, sched):
            opt.zero_grad()
            p.square().sum().backward()
            opt.step()
            sched.step()
        for _ in range(3):
            update(parameter, optimizer, scheduler)
        saved = copy.deepcopy({'weights': parameter.detach(), 'optimizer': optimizer.state_dict(),
                               'scheduler': scheduler.state_dict()})
        update(parameter, optimizer, scheduler)
        restored = torch.nn.Parameter(saved['weights'].clone())
        opt = torch.optim.AdamW([restored], lr=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1 / (step + 1))
        # Exercise the production loader on an actual serialized legacy shard.
        module = torch.nn.ParameterList([restored])
        worker = SimpleNamespace(rank=0, world_size=1, actor_optimizer=opt,
                                 actor_lr_scheduler=sched, actor_module_fsdp=module,
                                 _is_offload_optimizer=False,
                                 config=SimpleNamespace(model=SimpleNamespace(path='/saved/actor')))
        # Node-local scratch permits unlinking the mmap-backed fixture while the
        # restored optimizer still owns it; the shared NFS temp directory does not.
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            shard = Path(directory) / 'rank_0.pt'
            torch.save({'rank': 0, 'world_size': 1, 'scheduler_last_epoch': 3,
                        'optimizer': saved['optimizer'], 'lr_scheduler': saved['scheduler'],
                        'torch_cpu_rng': torch.get_rng_state()}, shard)
            record = Path(directory) / 'resume_record.json'
            record.write_text(json.dumps({'completed_global_steps': 3,
                'base_reference_model': '/original/base', 'training_data': '/data',
                'optimizer_scheduler_worker_rng_files': [{'rank': 0, 'path': str(shard),
                    'bytes': shard.stat().st_size, 'scheduler_last_epoch': 3}]}))
            _, report = restore_worker_optimizer(worker, record)
            self.assertEqual(report['completed_global_steps'], 3)
        update(restored, opt, sched)
        torch.testing.assert_close(restored, parameter, rtol=0, atol=0)
        self.assertEqual(sched.last_epoch, scheduler.last_epoch)
        wrong = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(4, dtype=torch.float64))])
        with self.assertRaises(ValueError):
            validate_optimizer_layout(wrong, saved['optimizer'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
