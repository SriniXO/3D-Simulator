// ---------- Physical properties per object type (used only when the file has no mass/friction) ----------
export const MATERIALS = {
  book:      { density: 650,  friction: 0.50, restitution: 0.05, color: 0x8c3b3b },
  mug:       { density: 550,  friction: 0.60, restitution: 0.10, color: 0xe8e2d6 },
  bottle:    { density: 450,  friction: 0.45, restitution: 0.10, color: 0x5fa8d3 },
  laptop:    { density: 1300, friction: 0.50, restitution: 0.05, color: 0x9aa0a6 },
  block:     { density: 600,  friction: 0.60, restitution: 0.15, color: 0xd9a25f },
  ball:      { density: 120,  friction: 0.70, restitution: 0.75, color: 0xd8e04a },
  cardboard: { density: 60,   friction: 0.55, restitution: 0.10, color: 0xb88a57 },
  box:       { density: 60,   friction: 0.55, restitution: 0.10, color: 0xb88a57 },
  vase:      { density: 500,  friction: 0.55, restitution: 0.05, color: 0x3f7f7a },
  frame:     { density: 700,  friction: 0.50, restitution: 0.05, color: 0x2f2f33 },
  plant:     { density: 700,  friction: 0.60, restitution: 0.05, color: 0x4f8a3c },
  candle:    { density: 900,  friction: 0.50, restitution: 0.05, color: 0xf2efe6 },
  lamp:      { density: 80,   friction: 0.60, restitution: 0.05, color: 0x666b73 },
  chair:     { density: 30,   friction: 0.50, restitution: 0.05, color: 0x7a6a55 },
  soft:      { density: 50,   friction: 0.70, restitution: 0.05, color: 0x6a7fa0 },
  plate:     { density: 800,  friction: 0.50, restitution: 0.05, color: 0xdddddd },
  default:   { density: 500,  friction: 0.50, restitution: 0.10, color: 0xb0b4ba },
};
export const VERDICT = {
  safe:    { name: 'Safe',        help: 'Slides or stays put from every side', color: 0x3fb36b },
  tip:     { name: 'May tip',     help: 'Ends up knocked over from at least one side', color: 0xf0a530 },
  fall:    { name: 'May fall',    help: 'Drops off what it stands on, or knocks something else off', color: 0xe5484d },
  heavy:   { name: 'Too heavy',   help: 'Needs more than the robot\'s strongest push', color: 0x5b8def },
  roll:    { name: 'Rolls away',  help: 'Ends up over 20 cm further than the robot pushed it', color: 0xa66cff },
  unreach: { name: 'Blocked',     help: 'No free side to push from', color: 0x7d838c },
};

// Test thresholds (also written into safety_map.json)
export const TH = { rollAway: 0.2, fallDrop: 0.2, tipDeg: 40, approachGap: 0.05, settleSec: 1.0, holdSec: 0.25, retract: 0.06, afterSec: 2.0,
             settleMoveH: 0.03, settleMoveV: 0.05, settleTilt: 15 };
export const PARK = { x: 0, y: -20, z: 0 };
