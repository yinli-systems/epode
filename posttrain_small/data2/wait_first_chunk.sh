until [ $(wc -l < /opt/epode_data2/pairs_note_s2pilot.gen_out.jsonl) -ge 8192 ]; do sleep 15; done
J=$(python3 -c "import json; print(json.load(open(\"/opt/epode_ev2/lq/running/1795719000003b_dpo_pilot_note.json\"))[\"pid\"])")
grep -q job_dpo_pilot_note.sh /proc/$J/cmdline && kill -TERM -- -$J
/opt/epode_ev2/lqsub.sh dpo_pilot_note2 40 "bash /opt/epode_data2/job_dpo_pilot_note2.sh"
cd /opt/epode_ev2/lq/queue && mv *_dpo_pilot_note2.json 1795719000003c_dpo_pilot_note2.json
echo "$(date -u) switched to 8192-pair pilot"
