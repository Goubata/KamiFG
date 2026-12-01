# device side (run as root): dump raw stacks of threads of $1 into /sdcard/kfgdeploy/stk
P=$1; O=/sdcard/kfgdeploy/stk; rm -rf $O; mkdir -p $O
cp /sdcard/kfgdeploy/memdump /data/local/tmp/memdump; chmod 755 /data/local/tmp/memdump
cp /proc/$P/maps $O/maps
for t in /proc/$P/task/*; do c=$(cat $t/comm); tid=$(basename $t)
  case "$c" in kfg*) ;; *) continue;; esac
  sc=$(cat $t/syscall); sp=$(echo $sc | awk '{print $(NF-1)}')
  echo "$tid $c $sc" > $O/$tid.info
  /data/local/tmp/memdump $P ${sp#0x} 16384 $O/$tid.stack >/dev/null
done
