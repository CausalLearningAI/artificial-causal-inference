# v2.17 Task 2: failure taxonomy of the top-50 held-out events (mice, all 72 non-SG videos, 431,712 frames)

Events = v2.17 Task 1 definition (local maxima, no two events of one video within 2 s, ranked over all held-out frames).
"Labelled" = a human label of the neuron's behaviour within +-1 s. Unlabelled events classified BY EYE by the agent from the
review pages (<name>_p0..p4.png; one frame per event, crop around the neuron's maximal patch), NOT blind to the label
status. (i) near-miss is decided from the labels (labelled within +-3 s but not +-1 s). Calls for (ii) are "probable":
one still frame, 1024-px store resolution.

| neuron (readout) | labelled | unlabelled | (i) near-miss +-3 s | (ii) probable annotator miss | (iii) other contact | (iv) wrong part / no contact | (v) artefact / mask |
|---|---|---|---|---|---|---|---|
| V_s1001 #222 nose-nose (WC/raw) | 22 | 28 | 0 | 17 (head-to-head contact, unlabelled) | 11 (huddles of 3-4 mice at the feeder, nose-body, 1 labelled nose-tail) | 0 | 0 |
| PREDk16_s2901 #127 nose-nose (C12/raw; v2.18 pick, pages v218_*) | 12 | 38 | 4 | 5 (head-to-head, unlabelled) | 29 (head of one mouse against the side / rear of another) | 0 | 0 |
| PREDk16_s2901 #287 nose-tail (C13/R1) | 11 | 39 | 5 | 14 (head of one mouse at the rear of another, chains along the wall) | 17 (side-by-side / huddle 8, head clusters 4, tail crossing 1, nose-nose labelled 1, other 3) | 3 (a lone mouse's back, no partner) | 0 |

Event ranks per category (for audit):
- #222 (ii): 5, 8, 10, 13, 17, 18, 19, 21, 22, 28, 31, 34, 35, 39, 45, 47, 49; (iii): 11, 12, 14, 15, 23, 25, 26, 30, 36, 42, 46.
- #127 (i): 5, 15, 19, 31; (ii): 9, 14, 20, 28, 37; (iii): the other 29 unlabelled ranks.
- #287 (i): 1, 6, 8, 9, 42; (ii): 4, 5, 14, 17, 24, 25, 26, 32, 36, 40, 41, 44, 49, 50; (iii): 7, 10, 11, 13, 15, 16, 18,
  19, 21, 23, 28, 29, 30, 33, 37, 45, 48; (iv): 2, 12, 38.

What the neurons encode (seen on the pages): #127 is a snout / head detector; read at contact patches its top events are a
head touching ANOTHER mouse anywhere (mostly the flank or rear), so it is a "nose-to-body contact" readout rather than
nose-nose; #222 fires on the meeting point of two heads (nose-nose and head-to-head
contact); #287 fires along the back / body midline of a mouse whose rear is touched by another mouse (the "receiving"
animal of nose-tail), which also lights up for side-by-side bodies and huddles.

Upper bounds if the probable misses were true labels (not a claim): #222 precision@50 events 0.44 -> 0.78; #287
0.22 -> 0.50 (0.60 with near-misses).

Fixable? (i) near-misses: timing tolerance / R1 smoothing, small. (ii) annotator misses: a label problem, not a model
problem; the held-out numbers under-state precision. A re-annotation of the top events (or annotator SG only) would
measure it. (iii) other contact is the model error: huddles (>= 3 mice in one blob) and side-by-side bodies. Candidate
label-free fixes: a geometry gate that drops multi-animal blobs of >= 3 mice, and a head-on-the-other-blob condition
(conjunction; tested in v2.17 for V_s1001 #453: no event F1 gain). (iv) and (v) are rare (3 and 0 of 100).
