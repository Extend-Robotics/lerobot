# Tianji setup and operation with LeRobot

Use this guide to connect a Tianji Marvin Pro cabinet to a Linux workstation, verify feedback from both arms and grippers, and run Pico 4 teleoperation or record an arms-only dataset.

- [Workstation setup](#workstation-setup)
- [Ethernet setup](#ethernet-setup)
- [Hardware checks](#hardware-checks)
- [Pico 4 service and USB connection](#pico-4-service-and-usb-connection)
- [Pico 4 preview](#pico-4-preview)
- [Teleoperation and recording](#teleoperation-and-recording)

## Workstation setup

Run the LeRobot commands from the repository root with the project's Python environment available. On this workstation the checkout is at:

```bash
cd /home/oleg/extend_lerobot/lerobot
uv run --no-sync python -c 'import sys; print(sys.executable)'
```

The examples use the project's environment. If you already activated a different LeRobot environment, use `uv run --active --no-sync` to select it explicitly. Keep `--no-sync` when using an environment with locally installed SDKs.

The Tianji teleoperation presets expect the Wuji M6 `libKine.so` and `ccs_m6.MvKDCfg` under `vendor/wuji-hand-teleop`. If they are installed elsewhere, update `robot.kinematics_library` and `robot.kinematics_model` in the preset you use.

## Ethernet setup

The presets use cabinet IP `6.6.7.190`. Give the workstation an unused address on the same subnet, such as `6.6.7.50/24`. Connect the controller to a dedicated Ethernet port or an isolated robot switch. Leave the robot connection's gateway and DNS unset so the workstation keeps its normal internet connection.

Power on the cabinet, connect the Ethernet cable, and use `ip -br link` and `nmcli device status` to identify the connected port. On this workstation, the built-in port is `eno1` and the USB adapter is `enx9c69d328e90f`. Follow the cable to determine which port reaches the cabinet.

### Dedicated Ethernet port

Replace `eno1` with the port connected to Tianji. Create the profile once, then use `connection up` whenever you need to reactivate it.

```bash
TIANJI_IF=eno1
sudo nmcli connection add type ethernet ifname "$TIANJI_IF" \
  con-name tianji-ethernet connection.autoconnect yes \
  connection.autoconnect-priority 100 ipv4.method manual \
  ipv4.addresses 6.6.7.50/24 ipv4.never-default yes ipv6.method disabled
sudo nmcli connection up tianji-ethernet ifname "$TIANJI_IF"
```

The autoconnect priority makes this profile preferred over lower-priority profiles on the same port.

### Shared Unitree Ethernet link

When Tianji and Unitree share the same Ethernet segment, append the Tianji address and a host route to the active Unitree adapter. This keeps the existing Unitree address and directs cabinet traffic over the shared link. Keep `6.6.7.50` on a single interface with carrier.

```bash
TIANJI_IF=enx9c69d328e90f
sudo nmcli device modify "$TIANJI_IF" \
  +ipv4.addresses 6.6.7.50/24 +ipv4.routes '6.6.7.190/32'
```

These settings are temporary. After the arm state check passes, save them to the shared profile if this is the permanent wiring. The saved settings apply on the next activation. [NetworkManager command reference](https://networkmanager.pages.freedesktop.org/NetworkManager/NetworkManager/nmcli.html)

```bash
sudo nmcli connection modify unitree-g1-ethernet \
  +ipv4.addresses 6.6.7.50/24 +ipv4.routes '6.6.7.190/32'
```

## Hardware checks

Check Ethernet first, then read both arms and any fitted grippers. Run the state checks individually before launching teleoperation. They do not command robot motion.

### Ethernet link, route, and ARP

Set `TIANJI_IF` to the port configured above if you opened a new terminal.

```bash
ip -br link show dev "$TIANJI_IF"
ip -br -4 addr show dev "$TIANJI_IF"
ip -4 route get 6.6.7.190
ping -I "$TIANJI_IF" -c 3 -W 1 6.6.7.190
ip -4 neigh show to 6.6.7.190 dev "$TIANJI_IF"
```

- The interface should show `LOWER_UP` and the route should show the expected `dev` and `src 6.6.7.50`.
- A neighbour entry with `lladdr` shows that a device answered ARP for the cabinet IP, even if ping gets no ICMP reply.
- For `NO-CARRIER`, check the cable, the cabinet or switch port, and the link LEDs. For `INCOMPLETE` or `FAILED`, confirm the cabinet's power and IP address and trace the cable path.
- If the route selects `eno1` while it has no carrier and the cabinet is on the USB adapter, revisit the [shared link configuration](#shared-unitree-ethernet-link).

### Arm joint state

Disconnect Pico teleoperation and Apex Robot before opening a Marvin SDK session.

```bash
uv run --no-sync python -u -m lerobot.robots.tianji.check_state 6.6.7.190
```

Success prints seven joint positions per arm in degrees. The Marvin SDK can print `Robot connected` before LeRobot receives joint feedback. If ARP resolves but joint feedback times out and you see a version warning, compare the cabinet software version with the bundled Marvin SDK. Use this check to diagnose feedback. The sine test moves the robot, and `--clear-fault` can clear latched faults.

### Gripper state over the Marvin SDK

Use this path for confirmed DM4310 motors. Keep Pico teleoperation and Apex Robot disconnected so the state reader has exclusive use of the Marvin SDK connection. The reader sends a status request to each motor.

```bash
uv run --no-sync python -m lerobot.robots.tianji_gripper.check_state \
  --transport sdk --robot-ip 6.6.7.190 --model dm4310 \
  --side both --left-id 1 --right-id 2
```

The left gripper is on cabinet Terminal A and the right on Terminal B. Replace IDs 1 and 2 if the motors are configured differently. For continuous sampling over a short interval, add `--duration 5`. Use `--side left` or `--side right` to isolate a gripper and `--timeout 10` to give the reader longer to collect replies.

Success prints a JSON object keyed by side. Each reading includes `gripper.pos` in motor radians, `gripper.vel` in rad/s, `gripper.effort` in N·m, a status code, and MOS and motor temperatures in °C. If only one side responds, the tool prints that reading and exits with a timeout naming the missing side and ID. Check that side's model, power, CAN wiring, and motor ID.

### Gripper state over Apex Tool (ROS 2)

Use this path when Apex Tool is already publishing gripper feedback. Source ROS 2 and use a LeRobot Python environment that can import `rclpy` and `std_msgs`. Match the DDS domain used by Apex Tool, including `ROS_DOMAIN_ID` if it is set explicitly.

```bash
uv run --no-sync python -m lerobot.robots.tianji_gripper.check_state \
  --transport ros2 --ros-namespace /tj --side both
```

The checker subscribes to `/tj/info/gripper_feedback_L` and `/tj/info/gripper_feedback_R` by default. It prints the first three Apex feedback values as `gripper.pos`, `gripper.vel`, and `gripper.effort`, in the units provided by Apex Tool. If feedback times out, check that both topics are visible with `ros2 topic list`, then confirm the namespace, DDS domain, and that Apex Tool is publishing for the selected side.

## Pico 4 service and USB connection

### Start the PC service on the workstation

Run these commands from the LeRobot checkout. If this environment still needs the XenseVR service or Python binding, install them once into the Python environment used by LeRobot:

```bash
PICO_PYTHON="$(uv run --no-sync python -c 'import sys; print(sys.executable)')" \
  bash scripts/pico4/install_sdk.sh
```

If using an activated environment, add `--active` to the `uv run` command. Install XRoboToolkit-PICO on the headset if needed. The version and installer prerequisites are listed in the [Pico 4 setup instructions](README.md).

Start the service and keep this terminal open while using the headset. Run one PC service instance at a time.

```bash
cd /home/oleg/extend_lerobot/lerobot
bash scripts/pico4/start_service.sh
```

### Connect the headset over USB

Use a USB data cable between the Pico headset and the workstation. Tianji cabinet traffic stays on its configured Ethernet link. Plugging in the headset cable alone leaves an existing Wi-Fi stream on Wi-Fi. The ADB reverse tunnel carries the headset stream over USB once XRoboToolkit connects to it.

1. Enable **USB debugging** in the headset's developer settings. If the settings are hidden, open **Settings → About this device** and tap the software version repeatedly to enable developer mode.
2. Connect the cable and accept **Allow USB debugging** inside the headset.
3. With the PC service running, open a second workstation terminal and create the tunnel:

   ```bash
   export PICO_ADB=/home/oleg/Documents/pico_teleop/tools/platform-tools/adb
   "$PICO_ADB" devices -l
   "$PICO_ADB" reverse tcp:63901 tcp:63901
   "$PICO_ADB" reverse --list
   ```

   The headset should appear with status `device`, and the reverse list should contain `tcp:63901 tcp:63901`. On another workstation, set `PICO_ADB` to its Android platform-tools executable. If several devices are attached, add `-s HEADSET_SERIAL` immediately after `"$PICO_ADB"` in each command.
4. In **XRoboToolkit**, disconnect any existing session. Set **PC Service** to **`127.0.0.1`**, enter the address without a scheme or port, and press **Connect**. Look for **WORKING**.
5. Enable **Head** and both **Controller** tracking, then turn on **Data & Control → Send**. Wake both controllers and keep the app in the foreground.

After reconnecting the USB cable, rebooting the headset, or restarting ADB, check `devices -l` and recreate the reverse mapping before reconnecting the app. If the headset shows `unauthorized` or `offline`, check the authorization prompt, data cable, and USB port.

To check the host listener, run `ss -ltnp '( sport = :63901 or sport = :60061 )'`. Port 63901 receives the headset stream and port 60061 serves the local Python SDK. To verify that controller samples reach LeRobot before connecting to Tianji, run the following from the checkout and stop it with Ctrl+C before starting the preview:

```bash
uv run --no-sync python examples/pico4/raw_controllers.py
```

For Wi-Fi, connect the headset and workstation to the same reachable LAN and set **PC Service** to the workstation's LAN address. [G1-D Pico service and USB setup](../unitree_g1d/PICO_G1D_TELEOPERATE_SETUP.md#5-host-terminal-a-start-the-pico-service)

## Pico 4 preview

With the [PC service and headset stream running](#pico-4-service-and-usb-connection) and both grips released, start the Tianji preview from the LeRobot root:

```bash
uv run --no-sync python examples/pico4/preview_tianji.py \
  --config configs/tianji_pico.json --output "/tmp/tianji-preview-$(date +%s).jsonl"
```

The preview reads joint feedback and computes the next arm targets with a read-only cabinet connection. Keep the headset still and check each controller in turn. Confirm that each side grip engages the corresponding arm, that target directions match the controller motion, and that releasing the grip holds the measured posture. Stop the preview before opening another SDK session.

## Teleoperation and recording

Clear the workspace before starting any of these presets. They use joint impedance, clear latched faults on connect, and can move to the configured starting pose once tracking is fresh and both grips are released. In the preset's `robot` section, set `move_to_start_on_connect` to `false` to start from the measured posture. Set `clear_faults_on_connect` to `false` if you need to preserve latched faults. Keep the headset stream running and disconnect Apex Robot before launching LeRobot.

### Arms only

```bash
uv run --no-sync lerobot-teleoperate --config_path=configs/tianji_pico.json
```

Each side grip engages its arm relative to the measured pose at engagement. Release the grip to hold the arm and reposition the controller before engaging again. Check one side at a time before operating both together.

### Arms and DM4310 grippers

Check both motors with the [SDK gripper state check](#gripper-state-over-the-marvin-sdk). In [the gripper preset](../../configs/tianji_pico_grippers.json), confirm each motor ID and set each side's `open_rad` and `closed_rad` to its measured motor positions at the intended endpoints. Use the SDK's `gripper.pos` in radians. Either endpoint may have the greater angle.

The preset enables grippers that report status 0 and verifies status 1 before arm startup. Disconnecting disables each motor enabled by the session. To require manual enabling, set `robot.enable_grippers_on_connect` to `false`. Start teleoperation with the following command.

```bash
uv run --no-sync lerobot-teleoperate --config_path=configs/tianji_pico_grippers.json
```

Each trigger moves its gripper between the configured endpoints independently of the arm grip button. Check the direction and travel of each side before using both together.

### Record an arms-only dataset

Review the dataset name, task description, and episode settings in [the recording preset](../../configs/tianji_pico_record.json). The preset records locally with Hub upload disabled.

```bash
uv run --no-sync lerobot-record --config_path=configs/tianji_pico_record.json
```

Use Ctrl+C to end teleoperation or to exit the recorder early. See the [Tianji and BiPico4 integration plan](TIANJI_BIPICO_INTEGRATION_PLAN.md) for kinematics, controller mapping, and the optional wrist calibration workflow.
