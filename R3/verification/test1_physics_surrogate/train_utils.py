import run_mf6_pilot_experiments as pilot
from hard_boundary import HardBCUNet

def model_for(hard, stats):
    model = HardBCUNet(stats, base=32) if hard else pilot.UNetSmall(base=32)
    return model.cuda()
