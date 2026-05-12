# Desktop_Pet
TUM 26sose CPS course project: Learning companion intelligent desktop pet robot based on Raspberry Pi 5.

Assumed project structure
```
Desktop_Pet/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── docs/                    
│   ├── architecture.md
│   ├── hardware.md
│   └── api.md
│
├── PC/                        # PC（runs OpenClaw / LLM）
│   ├── main.py
│   ├── agent/
│   │   ├── llm_wrapper.py
│   │   ├── prompt.py
│   │   └── memory.py
│   │
│   ├── MCP_tools/                 # MCP / tools（core）
│   │   ├── move.py
│   │   ├── emotion.py
│   │   ├── mode.py
│   │   └── __init__.py
│   │
│   ├── executor/              # tool executor
│   │   └── executor.py
│   │
│   └── comm/                  # communicate with Pi
│       ├── **api_server.py**      # receive json from pi, disposal pc+pi fusion state json
│       └── **pc_client.py**       # get app usage data(pc state json)
│
├── pi/                        #raspberry pi
│   ├── main.py
│   │
│   ├── api/                   # HTTP / WebSocket api
│   │   ├── server.py
│   │   └── routes.py
│   │
│   ├── sensors/               
│   │   ├── camera.py
│   │   ├── distance.py
│   │   └── emotion.py
│   │
│   ├── fusion/               
│   │   └── state_manager.py
│   │
│   ├── controller/            # motion controller
│   │   ├── motion.py
│   │   ├── safety.py
│   │   └── mode_manager.py
│   │
│   └── comm/                  # communicate with PC/esp32
│       ├── **pi_post.py**         # post pi fusion state to pc
│
├── esp32/                     # underlying control（C++/Arduino）
│   ├── main/
│   │   └── main.ino
│   │
│   ├── motor/
│   │   ├── motor_driver.h
│   │   └── motor_driver.cpp
│   │
│   ├── control/
│   │   ├── motion_control.h
│   │   └── motion_control.cpp
│   │
│   └── config/
│       └── pins.h
│
├── shared/                    # general protocal
│   ├── protocol.py            # cmd / state definition
│   ├── constants.py
│   └── schemas/
│       └── robot_schema.json
│
├── scripts/                   # tool scripts
│   ├── run_pc.sh
│   ├── run_pi.sh
│   └── deploy_esp32.sh
│
└── tests/
    ├── test_comm.py
    └── test_tools.py
```