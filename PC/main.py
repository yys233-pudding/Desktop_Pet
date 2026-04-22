import requests
from shared.protocol import move_cmd

PI_URL = "http://<PI_IP>:5000/cmd"  #substitute with your own Pi address

def send(cmd):
    r = requests.post(PI_URL, json=cmd)
    print(r.text)

if __name__ == "__main__":
    while True:
        text = input(">>> ")

        if text == "w":
            send(move_cmd("forward"))
        elif text == "s":
            send(move_cmd("backward"))
        elif text == "a":
            send(move_cmd("left"))
        elif text == "d":
            send(move_cmd("right"))
        elif text == "x":
            send(move_cmd("stop"))
