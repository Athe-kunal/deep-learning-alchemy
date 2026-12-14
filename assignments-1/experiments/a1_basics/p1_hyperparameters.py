from launch import launch_training_jobs
from train import TrainConfig

LEARNING_RATE_SCHEDULES = ("linear","cos","constant","wsd0.2")
RUN_NAME = "batch-size-128-lr-tuning-v1"
CONSTANT_RUN_NAME = "constant-lr-warmup-v1"

# Keep warmup at the same number of optimizer steps as the bs=64 default
# (1% of 9375 steps = ~93 steps). warmup_percent is a fraction of total steps,
# and total steps = num_train_sequences / batch_size, so it must grow with batch size.
BASE_WARMUP_STEPS = 93


def warmup_percent_for(batch_size, num_train_sequences=TrainConfig.num_train_sequences):
    total_steps = num_train_sequences // batch_size
    return round(BASE_WARMUP_STEPS / total_steps, 4)


RUNS = [
    # TrainConfig(learning_rate=3e-3,lr_schedule="linear",run_name_suffix=RUN_NAME,tags=(RUN_NAME,),force_run=True),
    # TrainConfig(learning_rate=3e-3,lr_schedule="cos",run_name_suffix=RUN_NAME,tags=(RUN_NAME,),force_run=True),
    # TrainConfig(learning_rate=3e-3,lr_schedule="constant",run_name_suffix=RUN_NAME,tags=(RUN_NAME,),force_run=True),
    # TrainConfig(learning_rate=3e-3,lr_schedule="wsd0.2",run_name_suffix=RUN_NAME,tags=(RUN_NAME,),force_run=True),
    # TrainConfig(learning_rate=3e-3,lr_schedule="wsd0.2",run_name_suffix=RUN_NAME,tags=(RUN_NAME,),force_run=True, warmup_percent=0.2),
    TrainConfig(learning_rate=4e-3,batch_size=128,run_name_suffix=RUN_NAME,tags=(RUN_NAME,),force_run=True, num_micro_batches=2, warmup_percent=warmup_percent_for(128)),
    TrainConfig(learning_rate=5e-3,batch_size=128,run_name_suffix=RUN_NAME,tags=(RUN_NAME,),force_run=True, num_micro_batches=2, warmup_percent=warmup_percent_for(128)),
    TrainConfig(learning_rate=6e-3,batch_size=128,run_name_suffix=RUN_NAME,tags=(RUN_NAME,),force_run=True, num_micro_batches=2, warmup_percent=warmup_percent_for(128)),
    # TrainConfig(learning_rate=1e-1,batch_size=128,run_name_suffix=RUN_NAME,tags=(RUN_NAME,),force_run=True, num_micro_batches=2, warmup_percent=warmup_percent_for(128)),
    # Constant LR now with the default 1% warmup (ConstantScheduler used to skip
    # warmup). Compare with the linear run in lr-scheduler-tuning-v1 to isolate decay.
    TrainConfig(learning_rate=3e-3,lr_schedule="constant",run_name_suffix=CONSTANT_RUN_NAME,tags=(CONSTANT_RUN_NAME,),force_run=True),
    # TrainConfig(learning_rate=3e-2,batch_size=256,run_name_suffix=RUN_NAME,tags=(RUN_NAME,),force_run=True, num_micro_batches=4, warmup_percent=warmup_percent_for(256)),
    # TrainConfig(learning_rate=3e-2,batch_size=512,run_name_suffix=RUN_NAME,tags=(RUN_NAME,),force_run=True, num_micro_batches=8, warmup_percent=warmup_percent_for(512)),
]

def main():
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
