"""
Command-line networking options shared by the scripts that stream gripper data
and commands over ZeroMQ between the robot and a remote computer.

A script that publishes (binds) opens a port and waits for receivers to connect.
It listens only on 127.0.0.1, so only receivers on the same machine can connect,
unless it is given -r/--remote, which makes it listen on all network interfaces so
a remote computer can connect too. A script that subscribes (connects) connects to
127.0.0.1 unless it is given the IP address of the machine it connects to, with
--robot_ip or --remote_computer_ip.

Typical use in a script:

    parser = argparse.ArgumentParser()
    nu.add_network_args(parser, ports=['images'], connect_to='robot')
    args = parser.parse_args()
    address = nu.connect_address(args.robot_ip, args.images_port)
"""
import subprocess

LOCALHOST = '127.0.0.1'

DEFAULT_CMD_PORT = 4407
"""Gripper commands, sent from the remote computer to the robot."""

DEFAULT_IMAGES_PORT = 4409
"""Gripper images and joint states, streamed from the robot."""

DEFAULT_TELEMETRY_PORT = 4410
"""Fast IMU and joint telemetry, streamed from the robot."""

_PORT_ARGS = {
    'cmd': ('--cmd_port', DEFAULT_CMD_PORT, 'gripper commands'),
    'images': ('--images_port', DEFAULT_IMAGES_PORT, 'gripper images and joint states'),
    'telemetry': ('--telemetry_port', DEFAULT_TELEMETRY_PORT, 'fast IMU and joint telemetry'),
}

_PEER_ARGS = {
    'robot': ('--robot_ip', 'robot'),
    'remote_computer': ('--remote_computer_ip', 'remote computer'),
}


def add_network_args(parser, ports, connect_to=None):
    """
    Adds a "Networking" argument group to an argparse parser:

      -r/--remote             only for scripts that connect to no one (connect_to
                              empty): listen on all network interfaces instead
                              of only on 127.0.0.1
      --robot_ip / --remote_computer_ip
                              IP of each machine in connect_to ('robot' and/or
                              'remote_computer'); without it, 127.0.0.1
      --cmd_port, --images_port, --telemetry_port
                              one per entry of ports ('cmd', 'images', 'telemetry')
      --network_debug         print the active network interfaces at startup
    """
    if isinstance(connect_to, str):
        connect_to = [connect_to]
    connect_to = connect_to or []

    group = parser.add_argument_group('Networking')
    if not connect_to:
        group.add_argument('-r', '--remote', action='store_true',
                           help=f'Listen on all network interfaces so a remote computer can connect, '
                                f'instead of only on {LOCALHOST} (this computer).')
    for peer in connect_to:
        flag, name = _PEER_ARGS[peer]
        group.add_argument(flag, type=str, default=None,
                           help=f'IP address of the {name} to connect to (default: {LOCALHOST}, this computer).')

    for port in ports:
        flag, default, description = _PORT_ARGS[port]
        group.add_argument(flag, type=int, default=default,
                           help=f'Port for {description} (default: {default}).')

    group.add_argument('--network_debug', action='store_true',
                       help='Print the active network interfaces at startup.')


def bind_address(remote, port):
    """ZMQ address for a socket that binds: all network interfaces with remote, otherwise 127.0.0.1."""
    return f'tcp://{"*" if remote else LOCALHOST}:{port}'


def connect_address(peer_ip, port):
    """ZMQ address for a socket that connects: peer_ip, or 127.0.0.1 without one."""
    return f'tcp://{peer_ip or LOCALHOST}:{port}'


def print_network_info(ports=(), debug=False):
    """Prints firewall advice for the given ports and, with debug, the active network interfaces."""
    example_port = ports[0] if ports else DEFAULT_IMAGES_PORT
    print("================================================================")
    print("WARNING: If you experience ZMQ connection issues between a")
    print("remote computer and the robot, please ensure the ports are")
    print("not blocked by a firewall.")
    print("")
    print("For example, the Uncomplicated Firewall (UFW) can be configured")
    print(f"to allow incoming TCP connections on port {example_port} by running: ")
    print(f"sudo ufw allow {example_port}/tcp")
    print("================================================================")
    if debug:
        print("\n[NETWORK DEBUG] Active Network Interfaces:")
        try:
            result = subprocess.run(['ip', '-4', '-br', 'addr'], capture_output=True, text=True, timeout=2)
            print(result.stdout)
            if 'tailscale0' in result.stdout:
                print("[NETWORK DEBUG] -> Tailscale active. If connecting remotely, ensure IPs use the 100.x.x.x Tailscale subnet.")
            else:
                print("[NETWORK DEBUG] -> Tailscale NOT found. Ensure devices are on the same local subnet.")
        except Exception as e:
            print(f"[NETWORK DEBUG] Failed to list interfaces: {e}")
        print("----------------------------------------------------------------\n")
