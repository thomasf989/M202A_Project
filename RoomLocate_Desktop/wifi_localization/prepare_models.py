"""Cache required localization weights during setup for later offline use."""


def main():
    import torch
    from ._vendor.lightglue import ALIKED, LightGlue
    torch.set_num_threads(2)
    print('Preparing localization models (download once, then reuse offline)...',flush=True)
    ALIKED(max_num_keypoints=2048).eval().cpu()
    LightGlue(features='aliked').eval().cpu()
    print('Localization models are ready.',flush=True)


if __name__=='__main__':main()
