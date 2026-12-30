"""
Helpers that let calibration and fingertip modeling work with every gripper the
robot can have fitted, without hardcoding any one gripper's travel:

  - SG4 V1 ('stretch_gripper', servo ID 23): reports `pos_pct`, range -100 to 300 pct.
  - SG4 V2 ('stretch_gripper', servo ID 26): reports `pos_pct`, but its wider servo
    range (range_deg [-32, 338]) makes its open limit ~1056 pct.
  - PJG / PG4 ('parallel_gripper'): reports `pos_mm`, the fingertip aperture in mm.

A calibrated model is a function of the gripper's reported position, in whatever
units that gripper reports. The model records which gripper, position key and
range it was calibrated with; models written before this was recorded were all
calibrated on SG4 V1, so they fall back to LEGACY_GRIPPER_INFO.
"""

GRIPPER_JOINTS = ('stretch_gripper', 'parallel_gripper')
"""The end-of-arm keys a gripper can report under: SG4 and PJG (PG4)."""

POSITION_KEYS = {
    'stretch_gripper': 'pos_pct',
    'parallel_gripper': 'pos_mm',
}
"""The status key holding each gripper's position."""

POSITION_UNITS = {
    'stretch_gripper': 'pct',
    'parallel_gripper': 'mm',
}

LEGACY_GRIPPER_INFO = {
    'joint': 'stretch_gripper',
    'tool': 'eoa_wrist_dw4_tool_sg4 (assumed: calibrated before the gripper was recorded)',
    'servo_id': 23,
    'position_key': 'pos_pct',
    'position_units': 'pct',
    'position_range': [-100.0, 300.0],
}
"""SG4 V1, which every model and data set without gripper metadata was calibrated on."""


def detect_gripper_joint(end_of_arm_status):
    """
    Returns the name of the gripper reporting in the end_of_arm status
    ('stretch_gripper' or 'parallel_gripper'), or None if there is none. Read off
    the status rather than the params, because the status is what the robot
    actually has fitted.
    """
    return next((name for name in GRIPPER_JOINTS if name in end_of_arm_status), None)


def position_key(gripper_joint):
    """The status key holding this gripper's position ('pos_pct' or 'pos_mm')."""
    if gripper_joint not in POSITION_KEYS:
        raise ValueError(f"Unsupported gripper '{gripper_joint}'. Supported: {GRIPPER_JOINTS}")
    return POSITION_KEYS[gripper_joint]


def gripper_position(gripper_state, key=None):
    """
    Returns the gripper position from a gripper state dict: either a joint state
    sent by the send_* scripts ({'joint': ..., 'pos_pct' or 'pos_mm': ...}), a
    stretch4_body gripper status, or a calibration data entry's
    gripper_status_before/after. Returns None if it holds no position.

    key: the position key to read. If None, uses whichever key the state has.
    """
    if not gripper_state:
        return None
    if key is not None:
        return gripper_state.get(key)
    joint = gripper_state.get('joint')
    if joint in POSITION_KEYS:
        return gripper_state.get(POSITION_KEYS[joint])
    for k in POSITION_KEYS.values():
        if k in gripper_state:
            return gripper_state[k]
    return None


def gripper_position_units(gripper_state):
    """The units of the position in a gripper state dict: 'mm' for PJG, 'pct' for SG4."""
    if gripper_state and (gripper_state.get('joint') == 'parallel_gripper' or 'pos_mm' in gripper_state):
        return 'mm'
    return 'pct'


def read_gripper_state(end_of_arm_status):
    """
    Returns (gripper_joint, gripper_data) for the gripper fitted to the robot,
    where gripper_data is the joint state sent alongside the gripper images:
    {'joint', 'effort', and 'pos_pct' (SG4) or 'pos_mm' (PJG)}. Also returns
    the raw gripper status, for its timestamp.
    """
    gripper_joint = detect_gripper_joint(end_of_arm_status)
    gripper_st = end_of_arm_status.get(gripper_joint, {}) if gripper_joint else {}
    gripper_data = {
        'joint': gripper_joint,
        'effort': gripper_st.get('effort', 0.0),
    }
    # Without a gripper, keep sending pos_pct as before so receivers still get a position
    key = position_key(gripper_joint) if gripper_joint is not None else 'pos_pct'
    gripper_data[key] = gripper_st.get(key, 0.0)
    return gripper_joint, gripper_data, gripper_st


def get_gripper_info(gripper_joint):
    """
    Describes the gripper fitted to this robot, using its stretch4_body robot
    params. Needs to run on the robot. Returns a dict that calibration data and
    models store under 'gripper':

        joint:          'stretch_gripper' or 'parallel_gripper'
        tool:           the robot's end-of-arm tool, e.g. 'eoa_wrist_dw4_tool_sg4_v2'
        position_key:   'pos_pct' or 'pos_mm'
        position_units: 'pct' or 'mm'
        position_range: [closed, open] in position units
    """
    from stretch4_body.core.robot_params import RobotParams
    from stretch4_body.utils.tool_metadata import get_tool_metadata

    _, robot_params = RobotParams.get_params()
    meta = get_tool_metadata(gripper_joint)
    closed, opened = meta.command_range
    command_to_position = command_to_position_scale(gripper_joint)

    info = {
        'joint': gripper_joint,
        'tool': robot_params.get('robot', {}).get('tool'),
        'position_key': position_key(gripper_joint),
        'position_units': POSITION_UNITS[gripper_joint],
        'position_range': [float(closed * command_to_position), float(opened * command_to_position)],
    }
    device_params = robot_params.get(gripper_joint, {})
    if 'id' in device_params:
        info['servo_id'] = int(device_params['id'])
    if 'range_deg' in device_params:
        info['range_deg'] = [float(v) for v in device_params['range_deg']]
    return info


def command_to_position_scale(gripper_joint):
    """
    Scale from the gripper's move_to()/move_by() command units to the units of
    the position it reports. SG4 takes and reports pct. PJG takes aperture in
    meters but reports pos_mm.
    """
    return 1000.0 if gripper_joint == 'parallel_gripper' else 1.0


def gripper_info_from_metadata(metadata):
    """
    Returns the gripper info stored in calibration data or model metadata,
    falling back to SG4 V1 for data and models written before it was stored.
    """
    gripper = (metadata or {}).get('gripper')
    if not gripper:
        return dict(LEGACY_GRIPPER_INFO)
    info = dict(gripper)
    info.setdefault('position_units', POSITION_UNITS.get(info.get('joint'), ''))
    return info


def get_fitted_gripper_info():
    """
    Describes the gripper this computer's robot params say is fitted (see
    get_gripper_info), using the robot named by HELLO_FLEET_ID. Returns
    {'joint': None, 'tool': ...} if the robot's tool has no gripper, or None if
    the robot params are not available, e.g. on a desktop without them.
    """
    try:
        from stretch4_body.core.robot_params import RobotParams
        from stretch4_body.utils.tool_metadata import get_tool_metadata
        _, robot_params = RobotParams.get_params()
        tool = robot_params['robot']['tool']
    except Exception:
        return None
    try:
        gripper_joint = get_tool_metadata(tool).tool_name
    except Exception:
        gripper_joint = None
    if gripper_joint not in GRIPPER_JOINTS:
        return {'joint': None, 'tool': tool}
    return get_gripper_info(gripper_joint)


class GripperModelMismatchError(RuntimeError):
    """Raised when a fingertip model is used with a gripper other than the one it was calibrated on."""


def describe_gripper(info):
    """A one-line, human-readable description of gripper info."""
    if not info or info.get('joint') is None:
        return f"no gripper (tool: {(info or {}).get('tool', 'unknown')})"
    low, high = info['position_range']
    desc = f"{info['joint']} (tool: {info.get('tool') or 'unknown'}"
    if info.get('servo_id') is not None:
        desc += f", servo ID: {info['servo_id']}"
    return desc + f"), {info['position_key']} range {low:g} to {high:g} {info.get('position_units', '')}".rstrip()


def gripper_matches(model_info, fitted_info, range_tolerance=0.01):
    """
    True if a model calibrated on the gripper described by model_info can be
    used with the gripper described by fitted_info: same gripper joint, same
    position key, and the same range to within range_tolerance of its span.
    This tells SG4 V1 (-100 to 300 pct) and SG4 V2 (-100 to ~1056 pct) apart.
    """
    if not fitted_info or fitted_info.get('joint') is None:
        return False
    if model_info['joint'] != fitted_info['joint']:
        return False
    if model_info['position_key'] != fitted_info['position_key']:
        return False
    model_range = [float(v) for v in model_info['position_range']]
    fitted_range = [float(v) for v in fitted_info['position_range']]
    tolerance = range_tolerance * max(abs(fitted_range[1] - fitted_range[0]), 1e-9)
    return all(abs(m - f) <= tolerance for m, f in zip(model_range, fitted_range))


def check_model_gripper(model_info, fitted_info, model_path=None, source=None):
    """Raises GripperModelMismatchError unless the model's gripper matches the fitted gripper."""
    if gripper_matches(model_info, fitted_info):
        return
    model_name = model_path if model_path else 'The fingertip model'
    msg = (f"{model_name} cannot be used with this robot's gripper.\n"
           f"  Model calibrated on: {describe_gripper(model_info)}\n"
           f"  Robot has fitted:    {describe_gripper(fitted_info)}"
           + (f" (according to {source})" if source else "") + "\n"
           f"  Recalibrate the gripper (stretch_capture_gripper_data, then stretch_fit_fingertip_model) "
           f"and sync the new model.")
    raise GripperModelMismatchError(msg)


def _gripper_signature(info):
    return (info.get('joint'), info.get('position_key'),
            tuple(float(v) for v in info.get('position_range') or ()))


class ModelGripperGuard:
    """
    Makes sure a fingertip model is only used with the gripper it was calibrated
    on, e.g. that an SG4 V1 model is never used on a robot with an SG4 V2.

    check_local() checks against this computer's robot params, if it has them.
    check_message() checks against the 'gripper_info' that the send_* scripts
    include with every message, which describes the gripper actually streaming.
    Both raise GripperModelMismatchError on a mismatch.
    """
    def __init__(self, model_gripper_info, model_path=None):
        self.model_info = model_gripper_info
        self.model_path = model_path
        self._verified = None
        self._locally_verified = False
        self._warned = False

    def check(self, fitted_info, source=None):
        signature = _gripper_signature(fitted_info) if fitted_info else None
        if signature is not None and signature == self._verified:
            return
        check_model_gripper(self.model_info, fitted_info, self.model_path, source)
        self._verified = signature

    def check_local(self):
        """Checks against this computer's robot params. Returns False if it has none."""
        fitted_info = get_fitted_gripper_info()
        if fitted_info is None:
            return False
        import os
        self.check(fitted_info, source=f"this computer's robot params for {os.environ.get('HELLO_FLEET_ID')}")
        self._locally_verified = True
        return True

    def check_message(self, msg):
        """Checks against the gripper_info sent with a message from a send_* script."""
        fitted_info = msg.get('gripper_info') if isinstance(msg, dict) else None
        if fitted_info is not None:
            self.check(fitted_info, source=f"the robot's stream ({msg.get('robot_id', 'unknown robot')})")
        elif not self._locally_verified and not self._warned:
            print("WARNING: Cannot verify that the fingertip model was calibrated on the robot's gripper: "
                  "the robot's stream does not report its gripper. Update the send_* script on the robot.")
            self._warned = True
