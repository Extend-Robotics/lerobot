# Tianji data collection after a reboot

This checklist assumes LeRobot, the camera publisher and XRoboToolkit are already installed. Use separate Mac SSH tabs for the camera publisher, Pico service and recorder.

## 1. Power and connect

Power on the Tianji cabinet, Jetson `vision`, Linux workstation and Pico. Keep the arm workspace and grippers clear, with the E-stop within reach. **USB is the default headset connection.** Connect the Pico to the **workstation** with a USB data cable and plug the pedals into the **Mac**.

From the Mac, open your usual interactive SSH session. On the workstation, check the robot-network routes.

```bash
ip -br -4 addr show dev eno1
ip -4 route get 6.6.7.190
ip -4 route get 6.6.7.100
```

Both routes should use `eno1` with source `6.6.7.50`. If the robot Ethernet profile failed to activate, bring up the known profile and recheck.

```bash
sudo nmcli connection up uuid f608363b-6f98-4bfc-b2c4-5dbdfe65a210 ifname eno1
```

## 2. Start the three cameras

Stop any Apex teleoperation session and disconnect Apex Robot. From a workstation tab, connect to `vision`.

```bash
ssh -t nvidia@6.6.7.100
```

On `vision`, close other camera viewers. Initialize the cameras once after boot, then start the publisher. Keep this tab open. [Gento camera startup](https://docs.gentorobotics.ai/software/cameras/)

```bash
if systemctl is-active --quiet apex-camera.service; then
  sudo systemctl stop apex-camera.service
fi && cd /home/nvidia/cam_geac && ./rb_camera.sh init && sleep 20 &&
  cd /home/nvidia/tianji-camera &&
  /usr/bin/python3 tianji_server.py --bind 6.6.7.100 --port 5556 --ids 0 4 5 --fps 30
```

Wait for `Ready on tcp://6.6.7.100:5556`. If the publisher files are missing, use the deployment commands in the [Tianji setup guide](TIANJI_NETWORK_SETUP.md#three-camera-jpeg-server).

## 3. Check arms and grippers

Run these from a separate workstation tab with no other robot control session open.

```bash
cd /home/oleg/extend_lerobot/lerobot
uv run --no-sync python -u -m lerobot.robots.tianji.check_state 6.6.7.190
uv run --no-sync python -m lerobot.robots.tianji_gripper.check_state \
  --transport sdk --robot-ip 6.6.7.190 --model dm4310 \
  --side both --left-id 1 --right-id 2
```

Expect seven joint readings per arm and a response from each gripper. The recording preset enables the grippers on connect. The current checkout’s gripper feedback timeout is disabled, so stop recording if either gripper stops responding.

## 4. Start Pico tracking over USB (default)

On the workstation, start the Pico PC service and leave this tab open.

```bash
cd /home/oleg/extend_lerobot/lerobot
bash scripts/pico4/start_service.sh
```

Put on the headset and accept **Allow USB debugging** if prompted. In the workstation’s recorder tab, set up the USB tunnel.

```bash
PICO_ADB=/home/oleg/Documents/pico_teleop/tools/platform-tools/adb
"$PICO_ADB" devices -l
"$PICO_ADB" reverse tcp:63901 tcp:63901
"$PICO_ADB" reverse --list
```

Look for headset status `device` and the `tcp:63901 tcp:63901` mapping. Recreate the mapping after a headset reboot or USB reconnect. [XRoboToolkit USB setup](https://github.com/XR-Robotics/XRoboToolkit-PC-Service-Pybind/issues/13)

### In the headset

1. From the Pico home screen, open **Library** and launch **XRoboToolkit**. If it’s missing from the main list, look in **Unknown**. [Pico app setup](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/docs/source/getting_started/vr_teleop_setup.md#pico-app)
2. In the app’s **Network** panel, disconnect any existing session. Select **Enter** next to **PC Service**, type `127.0.0.1`, confirm, then press **Connect**. Wait for **Status** to show **WORKING**.
3. Under **Tracking**, enable **Head** and **Controller**. Wake both controllers, turn on **Data & Control → Send**, and keep XRoboToolkit in the foreground. **Send** starts tracking output. Start the dataset recording from the workstation in step 5. [XRoboToolkit app controls](https://github.com/XR-Robotics/XRoboToolkit-Unity-Client#unity-ui-main-panel-reference)

On the workstation, check that tracking reaches LeRobot.

```bash
cd /home/oleg/extend_lerobot/lerobot
uv run --no-sync python examples/pico4/raw_controllers.py
```

Check that both controller poses update, then press Ctrl+C to exit the check.

## 5. Check pedals and start recording

In the current checkout, **right pedal = `c`** (save and advance) and **left pedal = `a`** (discard the current take and retry). Configure the Mac pedals to send those keys. If you use Karabiner, select the pedal device under **Simple Modifications**. [Karabiner key mapping](https://karabiner-elements.pqrs.org/docs/manual/configuration/configure-simple-modifications/)

In the recorder’s SSH tab, test the pedal output before starting LeRobot. Tap right, then left. Expect `ca`.

```bash
IFS= read -r -n 2 pedal_keys
printf '\nReceived %s\n' "$pedal_keys"
```

Release both controller grips and triggers before starting. This command appends to the dataset in the preset and skips the timed reset between episodes.

```bash
cd /home/oleg/extend_lerobot/lerobot
env -u DISPLAY -u WAYLAND_DISPLAY uv run --no-sync lerobot-record \
  --config_path=configs/tianji_pico_grippers_record.json \
  --resume=true \
  --dataset.reset_time_s=0
```

For a new dataset, replace `--resume=true` with `--dataset.root=/home/oleg/extend_lerobot/lerobot/datasets/<new-name>` using an unused directory name. Keep the recorder tab focused. The startup hint may still show `n` and `r`. The arrow keys also work.

Check each arm and gripper one at a time. Side grips engage the arms, and triggers operate the grippers. Press `q` to stop and wait for the recorder to finalize before closing the Pico and camera tabs.
