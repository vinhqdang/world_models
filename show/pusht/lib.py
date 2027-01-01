"""Push-T images at chosen states, encoded by the released LeWM checkpoint (quentinll/lewm-pusht, MIT licence).
LEWM points to the folder with config.json and weights.pt. State = agent x, y, block x, y, block angle."""
import json, os, numpy as np, torch
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
from stable_worldmodel.wm.lewm import LeWM
from stable_worldmodel.wm.lewm import module as M
from stable_worldmodel.envs.pusht.env import PushT
MEAN, STD = (torch.tensor(v).view(1, 3, 1, 1) for v in ([.485, .456, .406], [.229, .224, .225]))
def load():
    from transformers import ViTConfig, ViTModel
    d = os.environ["LEWM"]; c = json.load(open(d+"/config.json"))
    enc = ViTModel(ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768, image_size=224,
                             patch_size=14), add_pooling_layer=False, use_mask_token=False)
    mlp = lambda: M.MLP(input_dim=192, output_dim=192, hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d)
    clean = lambda q: {k: v for k, v in q.items() if not k.startswith("_")}
    m = LeWM(enc, M.Predictor(**clean(c["predictor"])), M.Embedder(**clean(c["action_encoder"])), mlp(), mlp())
    sd = torch.load(d+"/weights.pt", map_location="cpu", weights_only=True)
    for a, b in (("encoder.encoder.layer.", "encoder.layers."), (".attention.attention.query", ".attention.q_proj"),
                 (".attention.attention.key", ".attention.k_proj"), (".attention.attention.value", ".attention.v_proj"),
                 (".attention.output.dense", ".attention.o_proj"), (".intermediate.dense", ".mlp.fc1"), (".output.dense", ".mlp.fc2")):
        sd = {k.replace(a, b) if k.startswith("encoder.") else k: v for k, v in sd.items()}   # newer transformers names
    own = m.state_dict()
    if set(own) != set(sd): raise SystemExit(("names differ", sorted(set(own)-set(sd))[:12], sorted(set(sd)-set(own))[:12]))
    m.load_state_dict(sd); return m.eval()
_env = None
def place(s):
    global _env
    if _env is None: _env = PushT(); _env.reset(seed=0)
    e = _env
    e.agent.velocity = (0, 0); e.agent.position = (float(s[0]), float(s[1]))
    e.block.angle = float(s[4]); e.block.position = (float(s[2]), float(s[3]))
    e.space.reindex_shapes_for_body(e.agent); e.space.reindex_shapes_for_body(e.block)
    return e
def image(s): return place(s).render()
def ok(s):
    """No overlap of agent and block, block inside the walls."""
    e = place(s); bb = [x.bb for x in e.block.shapes]
    inside = min(b.left for b in bb) > 8 and min(b.bottom for b in bb) > 8 and max(b.right for b in bb) < 504 and max(b.top for b in bb) < 504
    return inside and min(x.point_query(e.agent.position).distance for x in e.block.shapes) > 16
@torch.no_grad()
def encode(m, S, bs=64):
    out = []
    for i in range(0, len(S), bs):
        x = torch.tensor(np.stack([image(s) for s in S[i:i+bs]])).permute(0, 3, 1, 2).float()/255
        out.append(m.encode({"pixels": ((x-MEAN)/STD)[:, None]})["emb"][:, 0])
    return torch.cat(out).double().numpy()
