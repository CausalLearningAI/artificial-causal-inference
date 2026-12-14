# BeeGFS slowdown, 2026-12-14: measurements and draft message to cluster IT

All numbers below come from logs on disk; MB = 10^6 bytes. Script and raw log:
`scripts/eci/v2/v212e_iotest.sh`, summary `scripts/eci/v2/v212e_iosum.py`,
log `results/vision/eci_v212e/iotest/v212e_iotest_5567858.out`.

## 1. What was measured (job 5567858, 6 CPU nodes zeta247, 248, 253, 254, 256, 257)

Every read is `dd iflag=direct bs=16M count=32` (512 MiB, no client page cache) of a different existing
1.6-2.9 GB file under `/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/v2_full/mice/v2.1_m5/videos/v2/*/tok.f16`
(files no running job was reading). Phases ran one after the other.

| phase | time (CET) | streams | nodes | aggregate MB/s | per stream MB/s (min / median / max) | per node MB/s |
|---|---|---|---|---|---|---|
| A | 18:46-18:49 | 1 | 1 | **3.0** | 3.0 | 3.0 |
| B | 18:49-18:53 | 6 (1 per node) | 6 | **12.1** | 2.0 / 2.2 / 2.8 | 2.0-2.8 |
| C | 18:53-19:00 | 24 (4 per node) | 6 | **33.6** | 1.4 / 2.4 / 7.5 | 7.9-15.8 |
| D | 19:00-19:04 | 1 GiB write, `oflag=direct` | 1 (zeta247) | **4.0** (write) | | |
| D | 19:04-19:08 | read-back of that file, `iflag=direct` | 1 (zeta247) | **4.4** | | |

NFS comparison (same job, same node, 19:08, 1 GiB `oflag=direct` write + `iflag=direct` read-back on `/nfs/scistore19`):
write 1,353 MB/s, read-back 3,323 MB/s (the read-back is likely served from the NFS server's memory; it only shows the
client and network path are fast). Both test files were deleted.

Earlier today, same store, our own jobs (from their logs):
- 16 parallel `cp` streams on ONE node: 19-26 MB/s (staging jobs 5538146 / 5538159 / 5539285, 13:35-15:30;
  `results/vision/eci_v2_12/logs/v212stage_*.out`), and 19 MB/s for job 5565759 at 17:49-18:23.
- 16 parallel `dd` streams on one node, 7-21 GB files: 17-27 MB/s (`results/vision/eci_v212a/logs/l_*.out`).

Two to three weeks ago, same token store, ONE process reading sequentially (no parallel streams) while encoding on a GPU
(`results/vision/eci_v2_10/logs/`):
- 2026-11-26 15:31-16:07, gpu277: whole CRIM13 store, 235.8 GB in 2,084 s = **113 MB/s** (lower bound; the job also encoded).
- 2026-12-01 08:51-09:33, gpu266: whole frogs store, 173.0 GB in 2,500 s = **69 MB/s** (and it wrote 64.6 GB of codes
  back to BeeGFS in the same job).

So one stream is now ~3 MB/s against 69-113 MB/s then: **23-38x slower per process.**

### Reading of the scaling result
- Aggregate read throughput grows with the number of parallel streams (1 -> 6 -> 24 streams: 3.0 -> 12.1 -> 33.6 MB/s),
  and each stream stays at ~1.4-3 MB/s wherever it runs. Spreading the same streams over more client nodes does not raise
  the per-stream rate (B: 6 nodes x 1 stream = 2.2 MB/s each; one node with 16 streams earlier: ~1.2-1.6 MB/s each).
- This looks like a **per-request latency limit on the server side** (each 16 MiB request takes ~5-8 s), not a per-client-node
  bandwidth cap: the client nodes, the network (RDMA to beeoss1-3 and scistore22) and the file layout are the same as two weeks
  ago. We cannot see the server side (no `beegfs-ctl` on the clients).
- A larger, unplanned data point: from 18:57 an array of our own jobs (v212a_lab, job 5568125) ran ~20 tasks on 13 nodes
  (delta204-205, eta379-402, zeta250-258), each copying one 7.07 GB file with 16 `dd` streams (~300 streams in total).
  19 tasks finished staging by 19:24: 134.4 GB between 18:57:14 and 19:23:43 = **84.6 MB/s in total** (a lower bound on
  the peak: the span uses job start times), 5.8-21.7 MB/s per task, i.e. ~0.4-1.4 MB/s per stream.
  So 24 streams -> 33.6 MB/s and ~300 streams -> ~85 MB/s: total throughput still grows with streams, but far less than in
  proportion. **The whole file system now gives our group roughly what ONE process got two weeks ago (69-113 MB/s).**
- We did not find a hard ceiling. Phase C is an upper-load test with caveats: from 18:53 another
  30 of our CPU jobs started reading BeeGFS, and from 18:57 an array of 20 of our jobs each started 16 `dd` streams (see 2).
  So phase C (and the write test D) ran next to heavy load from our own group.
- Our side also contains one bad access pattern: 5 jobs (v212s512_*, since 17:26) read columns 0-511 of row-major
  (N x 4096) float16 files through `np.load(mmap_mode='r')[:, :512]`, i.e. 1 KB out of every 8 KB row via page faults.
  After 77 min they had read 50-217 MB each with 12 s of CPU (`sstat`): nearly idle, but they keep small random reads
  queued on the servers.

## 2. Our own share of the load (squeue at 18:55 and 19:03, user rcadei)

Running jobs that read or write BeeGFS:

| job type | count | started | BeeGFS use |
|---|---|---|---|
| v212stage (GPU, gpu276 / gpu267) | 2 | 13:35 | staged copy done; writing (N x 4096) float16 codes to BeeGFS |
| v212rescue (GPU, gpu277 / gpu273) | 2 | 17:49 | 16 parallel `cp` streams each from BeeGFS, then codes to BeeGFS |
| v212s512 (CPU, eta337) | 5 | 17:26 | mmap column reads of 4.5-5.9 GB code files (pattern above) |
| v212d frogs (CPU, eta407) | 1 | 16:23 | staged at start; writes ~2 layout files at the end |
| v212nfg (CPU) | 2 | 18:51 | reads token-store index files |
| v212va2 (CPU) | 13 running, 36 pending | 18:53 | reads code files |
| v212a_lab array (CPU) | 20 running (of 66, max 20 at once) | 18:57 | **16 `dd` streams each = up to 320 streams** |
| v212e_iotest (this test) | 1 (6 nodes) | 18:46 | up to 24 streams, 1 GiB write |

At 19:03 that is up to ~350 concurrent read streams from our group (mostly the v212a_lab array, which started after the
slowdown was already measured at 13:15 and at 18:46-18:53). The slowdown itself predates that array: one stream was at
~3-4 MB/s at 13:15 and at 18:46 (phase A), when our group had ~10 jobs on BeeGFS. Another user's ~5,000 CPU jobs since
17:24 write to /nfs/scistore23, not BeeGFS (the volume is shared, so we cannot rule out other BeeGFS users we cannot see).

## 3. Draft message to cluster IT (Slack)

> Hi, we see very slow reads on BeeGFS (`/mnt/beegfs`, beegfs_legacy) since at least 13:15 today (Mon 2026-12-14).
> Measured with `dd iflag=direct bs=16M` on existing 1.6-2.9 GB files under `/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/`:
> - 1 stream, zeta247, 18:46: 3.0 MB/s
> - 6 streams on 6 nodes (zeta247/248/253/254/256/257), 18:49: 12.1 MB/s total, 2.0-2.8 MB/s per stream
> - 24 streams on the same 6 nodes, 18:53: 33.6 MB/s total, median 2.4 MB/s per stream
> - ~300 streams from ~20 jobs on 13 nodes, 18:57-19:24: ~85 MB/s total
> - 1 GiB direct write, zeta247, 19:00: 4.0 MB/s; reading it back: 4.4 MB/s
> The same from the login node gpu136 and from GPU nodes (gpu267, gpu273, gpu276, gpu277): ~2-4 MB/s per stream,
> 19-26 MB/s with 16 streams on one node. NFS (scistore19) is fast from the same node (1 GiB direct write at 1.35 GB/s).
> For comparison, on 2026-11-26 (gpu277) and 2026-12-01 (gpu266) one process read the same directory tree at 113 and 69 MB/s.
> Throughput grows with the number of streams but each stream stays at ~2-3 MB/s, so it looks like high per-request latency
> on the storage side rather than a client or network limit. The volume is 89% full (142 TB free of 1.3 PB).
> Our group's jobs have been reading BeeGFS in parallel this afternoon (up to ~300 streams between 18:57 and 19:25); we are reducing
> that now and are happy to throttle further if that helps. Could you check the storage targets / servers (beeoss1-3, scistore22)?
> Thanks!

(Before sending: reduce our own streams first, see section 4, and update the "up to a few hundred streams" line to what is
still running.)

## 4. What we change on our side
- No mmap column reads of wide code files on BeeGFS: stage the file with a few sequential streams, or store the columns that
  are read (latents 0-511) as their own file.
- Cap our concurrent BeeGFS streams (e.g. 16 dd streams x 20 array tasks = 320 is far more than the 24 streams that gave
  33.6 MB/s); prefer many tasks with 2 streams each over few tasks with 16 each.
- Lab codes for v2 discovery: `scripts/eci/v2/v212e_codes.*` (one store read for all dictionaries, latents 0-511 only).
