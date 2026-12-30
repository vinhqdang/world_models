"""Shared constants for the step-1 kill test. Values follow PLAN.md sections 2-5."""

HF_REPO = "fin-ai-lab/Market-1T-1Hz-2019H2-2020-daystore"
HF_PREFIX = "1Hz_daystore"

# Calendar months per split (PLAN.md section 2). Days are assigned by their month.
SPLIT_MONTHS = {
    "enc": ["2019-07", "2019-08", "2019-09", "2019-10"],   # encoder training, 86 days
    "b1fit": ["2019-11"],                                    # block 1 ridge fit, 19 days
    "b1test": ["2019-12", "2020-01"],                        # block 1 test, 41 days
    "b2fit": ["2020-08"],                                    # block 2 ridge fit, 21 days
    "b2test": ["2020-09"],                                   # block 2 test, 21 days
}
TRAIN_SPLIT = "enc"
PROBE_SPLITS = ("b1fit", "b1test", "b2fit", "b2test")

N_TICKERS_PER_DAY = 300     # fixed hash sample of the released universe
WINDOWS_PER_DAY = 26        # 15-minute windows, 09:30-16:00
SEC_PER_WINDOW = 900        # 1 Hz rows per window
ROWS_2S = 450               # 2-second rows per window
N_CHANNELS = 9              # bid, vwap, high, low, ask, bid_size, ask_size, volume, n
PRICE_CHANNELS = (0, 1, 2, 3, 4)
SIZE_GROUPS = ((5, 6), (7,), (8,))
VIEW_LEN = 128              # model input length (7 s average per bucket)
PATCH = 4
N_INFO = 8                  # log(relsd), 3 x (mean, log sd), time of day
SEQ_LEN = 13                # windows per predictor sequence (half day)
SEQ_STARTS = WINDOWS_PER_DAY - SEQ_LEN + 1  # window index 0..13 can start a sequence
WARP_KNOTS = 8
WARP_STRENGTH = 0.75        # PLAN.md section 3 (the repo's config default is 0.25)
VOLUME_CLIP = 65000.0       # float16 saturation guard for size/volume/count channels
PRICE_CLIP_BPS = 60000.0     # float16 overflow guard for prices in bps from the first midpoint
