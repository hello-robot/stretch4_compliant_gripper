"""
Command-line networking options shared by the scripts that stream gripper data
and commands over ZeroMQ between the robot and a remote computer.

By default every script talks over 127.0.0.1, so senders and receivers run on the
same machine. To go over the network instead:

  - a script that connects is given the IP address of the machine it connects to,
    with --robot_ip or --remote_computer_ip;
  - a script that only publishes (binds) is given -r/--remote, and then listens on
    all interfaces.

Typical use in a script:

    parser = argparse.ArgumentParser()
    nu.add_network_args(parser, ports=['images'], connect_to='robot')
    args = parser.parse_args()
    nu.check_network_args(parser, args)  # sets args.remote when --robot_ip is given
    address = nu.connect_address(args.remote, args.robot_ip, args.images_port)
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

      -r/--remote             use the network instead of 127.0.0.1; implied by
                              --robot_ip / --remote_computer_ip
      --robot_ip / --remote_computer_ip
                              IP of each machine in connect_to ('robot' and/or
                              'remote_computer'); giving one uses the network
      --cmd_port, --images_port, --telemetry_port
                              one per entry of ports ('cmd', 'images', 'telemetry')
      --network_debug         print the active network interfaces at startup

    Call check_network_args() after parsing: it sets args.remote when a peer IP is given.
    """
    if isinstance(connect_to, str):
        connect_to = [connect_to]
    connect_to = connect_to or []

    group = parser.add_argument_group('Networking')
    if connect_to:
        peers = ' and '.join(_PEER_ARGS[peer][0] for peer in connect_to)
        remote_help = f'Use the network instead of {LOCALHOST}. Not needed: implied by {peers}.'
    else:
        remote_help = f'Listen on all network interfaces so a remote computer can connect, instead of only on {LOCALHOST}.'
    group.add_argument('-r', '--remote', action='store_true', help=remote_help)

    for peer in connect_to:
        flag, name = _PEER_ARGS[peer]
        group.add_argument(flag, type=str, default=None,
                           help=f'IP address of the {name}. Connects over the network instead of over {LOCALHOST}.')

    for port in ports:
        flag, default, description = _PORT_ARGS[port]
        group.add_argument(flag, type=int, default=default,
                           help=f'Port for {description} (default: {default}).')

    group.add_argument('--network_debug', action='store_true',
                       help='Print the active network interfaces at startup.')


def check_network_args(parser, args):
    """
    Sets args.remote when the script was given a peer IP (--robot_ip or
    --remote_computer_ip), and exits with a usage error if it is to use the
    network but is missing a peer IP it needs.
    """
    peers = [(flag, name, getattr(args, flag.lstrip('-')))
             for flag, name in _PEER_ARGS.values() if hasattr(args, flag.lstrip('-'))]
    if any(ip is not None for _, _, ip in peers):
        args.remote = True
    if not getattr(args, 'remote', False):
        return
    for flag, name, ip in peers:
        if ip is None:
            parser.error(f'--remote requires {flag}, the IP address of the {name}.')


def bind_address(remote, port):
    """ZMQ address for a socket that binds: all interfaces with remote, otherwise 127.0.0.1."""
    host = '*' if remote else LOCALHOST
    return f'tcp://{host}:{port}'


def connect_address(remote, peer_ip, port):
    """ZMQ address for a socket that connects: peer_ip with remote, otherwise 127.0.0.1."""
    host = peer_ip if remote else LOCALHOST
    return f'tcp://{host}:{port}'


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
