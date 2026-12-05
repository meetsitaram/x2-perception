# AgiBot X2 Ultra description (X2_URDF v1.3.0) - fetched, not stored

`setup/fetch_x2_description.sh` unpacks AgiBot's `X2_URDF-v1.3.0.zip` here (`X2_URDF-v1.3.0/`, git-ignored) and assembles
`third_party/x2_robot_description/` (the folder `PA_ROBOT_DIR` points at) from its 45 meshes plus the model files in
`third_party/sonic/x2_description_variants/`.

- Package: AgiBot X2_URDF v1.3.0, maintainer agibot.com; `package.xml` declares `<license>MIT</license>`.
- Zip used: sha256 `e3e14a9631054a14659a2fb9445c4cec8224d88bd489b071bc9ea97853918bf0`, 48,134,733 bytes (the user's copy,
  `~/Projects/GR00T-WholeBodyControl/agibot-x2-references/X2_URDF-v1.3.0.zip`).
- `MESHES.sha256`: the 45 meshes. They are byte-identical to SONIC's copy (gwbc-x2) and to the copy the ACP training run loads
  (checked 2026-12-05; SONIC's folder adds only a README and a .gitignore).

## Where to get the zip (checked 2026-12-05)

- The link SONIC's setup used, `https://x2-aimdk.agibot.com/en/latest/_downloads/2ffc9785259556f409e385974a7a0461/X2_URDF-v1.3.0.zip`,
  now redirects to a 403: AgiBot no longer serves v1.3.0 there.
- AgiBot's docs (`x2-aimdk.agibot.com/en/latest/get_sdk/index.html`) now link `X2_URDF.zip` (90 MB, dated 2026-11-23; a newer
  release, not checked here) and `https://github.com/AgibotTech/agibot_x2_urdf` (license Mulan PSL v2). That repository holds an
  `X2_URDF-v1.3.0/` folder whose meshes are NOT all ours: 41 of 45 match, `torso_link`, `lidar_link`, `left_wrist_hand_link`
  and `right_wrist_hand_link` differ; it also holds `X2_URDF-v1.4.0/`.
- So the default is a local zip (`--zip PATH`); `--url URL` works for any copy whose sha256 or meshes match.

## Vendor SDK (aimdk_msgs)

The robot's ROS messages come from AgiBot's SDK `lx2501_3` (SDK version 0.9.0.4, installed on the robot under
`/agibot/software/housekeeper/bin/aimdk_msgs`). Nothing from it is copied into this repo: in that SDK (version 0.9.0.4) the
`aimdk_msgs` package.xml says `<license>TODO: License declaration</license>` and the SDK has no LICENSE file (only its
bundled ruckig is MIT). Get it from AgiBot (x2-aimdk.agibot.com, "Get the SDK") or use the copy installed on the robot.
