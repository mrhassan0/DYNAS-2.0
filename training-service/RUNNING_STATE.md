Training protection and recovery state

Verified: 2026-11-11T20:57:00.235610+06:00

Service: dynas-flat-queue.service (user1 user service).
Lingering: enabled. Service enabled at boot. Restart on failure after 30 seconds.
Queue: GNN, Invariant, Attention; evaluate each before advancing.
Current queue state: state.json. Resume checkpoint at launch: /home/user1/Desktop/DYNAS/NASimEmu-agents/wandb/offline-run-20261110_052927-wpc9izrl/files/model.pt
Live checkpoints: NASimEmu-agents/wandb/offline-run-*/files/model.pt.
Logs: /home/user1/dynas_td_flat_queue.log and /home/user1/dynas_td_qwen_capped_{gnn,inv,att}.log.
Home and training-service directory: owner-only access. Service and control files: owner-only read/write.
Other ordinary UIDs cannot signal user1 processes or access private training controls.
Root/sudo administrators, anyone acting as user1, shutdown and power loss remain outside this protection.
