#!/bin/bash
# v2.12e storage diagnosis (2026-12-14): does BeeGFS read throughput scale across client nodes (client-side limit) or stay
# flat (server-side limit)? One job on 6 DIFFERENT nodes, phases run one after the other, every stream is
# dd iflag=direct bs=16M count=32 (512 MiB, no client page cache) of a DIFFERENT existing token-store file
# (mice v2 videos, not read by any running job; list in results/vision/eci_v212e/iotest/files.txt).
#   A  1 stream on 1 node                      (single-stream baseline)
#   B  1 stream on each of 6 nodes at once     (6 streams)
#   C  4 streams on each of 6 nodes at once    (24 streams)
#   D  rank 0 only: write 1 GiB (oflag=direct) to BeeGFS tmp_iotest + read it back (iflag=direct), same on NFS; both deleted
# Every stream logs: phase host file start_epoch end_epoch bytes (dd's own count; a stream still running after 420 s is
# stopped with SIGINT and dd reports the bytes it read). Summary: scripts/eci/v2/v212e_iosum.py <log>.
#   sbatch scripts/eci/v2/v212e_iotest.sh
#SBATCH --job-name=v212e_iotest
#SBATCH --partition=defaultp
#SBATCH --nodes=6
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212e/iotest/%x_%j.out
set -uo pipefail
D=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212e/iotest
export LIST=$D/files.txt
echo "job $SLURM_JOB_ID nodes $SLURM_JOB_NODELIST start $(date -Is)"

# one dd stream: rd <phase> <file index (1-based line of LIST)>
cat > $D/rd_$SLURM_JOB_ID.sh <<'EOF'
#!/bin/bash
ph=$1; i=$2
f=$(sed -n "${i}p" $LIST)
t0=$(date +%s.%N)
out=$(timeout -s INT 420 dd if=$f of=/dev/null iflag=direct bs=16M count=32 2>&1)
t1=$(date +%s.%N)
b=$(echo "$out" | awk '/bytes/ {print $1; exit}')
echo "STREAM $ph $(hostname) $f $t0 $t1 ${b:-0}"
EOF
chmod +x $D/rd_$SLURM_JOB_ID.sh
RD=$D/rd_$SLURM_JOB_ID.sh

echo "== A $(date -Is)"
srun -N1 -n1 --exclusive $RD A 1
echo "== B $(date -Is)"
srun -N6 -n6 --ntasks-per-node=1 bash -c "$RD B \$((2 + SLURM_PROCID))"
echo "== C $(date -Is)"
srun -N6 -n6 --ntasks-per-node=1 bash -c "for j in 0 1 2 3; do $RD C \$((8 + 4 * SLURM_PROCID + j)) & done; wait"
echo "== D $(date -Is)"
for fs in /mnt/beegfs/locatgrp/shared/rcadei/tmp_iotest /nfs/scistore19/locatgrp/rcadei/tmp_iotest; do
  mkdir -p $fs; f=$fs/w_$SLURM_JOB_ID.bin
  t0=$(date +%s.%N); o=$(timeout -s INT 600 dd if=/dev/zero of=$f oflag=direct bs=16M count=64 2>&1); t1=$(date +%s.%N)
  echo "WRITE $fs $(hostname) $t0 $t1 $(echo "$o" | awk '/bytes/ {print $1; exit}')"
  t0=$(date +%s.%N); o=$(timeout -s INT 600 dd if=$f of=/dev/null iflag=direct bs=16M 2>&1); t1=$(date +%s.%N)
  echo "READBACK $fs $(hostname) $t0 $t1 $(echo "$o" | awk '/bytes/ {print $1; exit}')"
  rm -f $f; rmdir $fs 2>/dev/null
done
rm -f $RD
echo "end $(date -Is)"
