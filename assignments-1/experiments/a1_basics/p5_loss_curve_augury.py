from launch import launch_training_jobs
from train import TrainConfig


# Loss-curve quiz (handout p. 16): the four candidate configs. Three already
# exist from P1 with these exact settings:
#   standard   -> model-d8-lr0.003-tok614M-lr-tuning-v1
#   bs 256     -> batch-size tuning run (lr 3e-3, 1% warmup)
#   lr 3e-4    -> model-d8-lr0.0003-tok614M-lr-tuning-v1
# Only lr 0.009 at the default recipe is new.
QUIZ_LR009 = "p5-quiz-lr009-v1"
RUNS = [
    TrainConfig(learning_rate=0.009, run_name_suffix=QUIZ_LR009, tags=(QUIZ_LR009,)),
]


def main():
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
