# Choosing foreign traffic clips for a Vietnamese target by optimal transport: first screen (2027-01-02)

Screen of a student proposal ("Condition-Aware Optimal Transport for Cross-Domain Traffic Video Retrieval"). No rule was frozen beforehand;
this is a screen, not a result. Scripts: `features.py`, `pilot.py` (helpers; its own numbers are void, see below), `pilot2.py`, `turns.py`.

Data: 182 Vietnamese dashcam clips (Zalo AI Challenge 2025, third-party copy, licence not stated; 170 after merging copies, 13 at night) and the
public test part of the Nexar collision set (667 clips = 288 events, 94 at night). Features: frozen V-JEPA 2 ViT-L, 16 frames, mean over tokens;
OpenCV DIS flow as direction by speed histograms on a 3x3 grid. No video is kept in the repository.

## Two faults in the candidate data, found by looking at the clips
- Nexar cuts each event into about three nearly identical clips (91 percent of clips have a copy). Without merging, nearest neighbours chose 20
  clips from only 11 events, transport from 15, and content scores were inflated.
- Its light label calls most night clips "Normal" (184 of the 219 clips darker than 60). Night is taken from brightness instead, checked by eye.
The first version of the analysis had both faults and its table was discarded.

## Findings
1. **The encoder knows the source.** Linear probe Vietnam against Nexar: AUC 0.965 (0.988 on day clips only); 99 percent of nearest neighbours are
   from the same source (53 expected by chance). Inside Nexar: night 0.990, highway 0.839, rain 0.702 (13 clips only).
2. **That does not spoil selection by night.** The offset is shared by all candidates: with the encoder, nearest neighbours of Vietnamese night clips
   are 96 percent night (pool 33), 100 after removing each source's mean. Night is the easiest condition there is.
3. **Flow added nothing here (RQ1).** Across sources flow alone is at or below chance for night (17 to 33 percent), and adding it lowers the encoder
   from 96 to 59 (raw). Inside Nexar it also lowers highway (37 to 30). No manoeuvre label exists, so cut-in, where flow should help, is untested.
4. **Transport beats pooled nearest neighbours on mixed targets, but not a simple rule (RQ2).** Target half night, encoder, centred: percent night among
   20 chosen: nearest 25, nearest + farthest 29, transport 56, and "each target clip in turn takes its nearest free clip" 52. Mean error of the share
   over the three mixes: in turn 3 to 7 points, transport 3 to 12 (centred), 3 to 6 and 4 to 8 (raw). Transport's own cost is only 1 to 3 percent lower.
   For a pure target, nearest and transport are equal (100 and 100).

## Reading
The gain credited to transport comes from giving every target clip equal weight, which the in-turn rule also does. As written, RQ2 would compare
transport with rivals that lack this and would report a gain that is not transport's. RQ1 needs manoeuvre labels to be asked at all.
What is left where transport could matter: targets with no match in the pool (partial transport can decline, the in-turn rule cannot). Not tested.

Limits: 13 night clips from few drives, draws overlap, so the spreads are too small; one encoder, one pooling, one light flow method (not
FlowFormer++); transport solved greedily; the brightness bar was set after looking at the clips.
