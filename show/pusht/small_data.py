"""Push-T play (agent pushed towards the block most of the time) as 64 x 64 images, and the bank of test tasks. SMALL = output folder.
usage: small_data.py play PART | bank"""
import os, sys, cv2, time, numpy as np
src = open("slow_tasks.py").read(); ex_ = open("explore.py").read(); exec(ex_[:ex_.index("m = lib.load()")])
TASKS["fixed pose"] = (lambda s, q: st(q, bx=180, by=300, t=2.), lambda s, e: np.maximum(np.hypot(e[:, 2]-180, e[:, 3]-300)/20, ang(e[:, 4]-2.)/.35))
TASKS["shift, any angle"] = (lambda s, q: st(q, bx=s[2]+100, by=s[3]), lambda s, e: np.hypot(e[:, 2]-s[:, 2]-100, e[:, 3]-s[:, 3])/20)
out = os.environ["SMALL"]; snap = lambda: cv2.resize(lib._env.render(), (64, 64), interpolation=cv2.INTER_AREA); im = lambda S_: np.stack([(lib.place(s), snap())[1] for s in S_])
def frame(e): return np.r_[e.agent.position, e.block.position, e.block.angle % TAU]
if __name__ == "__main__":
    if sys.argv[1] == "play":
        part = int(sys.argv[2]); r = np.random.default_rng(5000+part); I, A, P = [], [], []; t0 = time.time()
        while len(I) < 5000:
            e = lib.place(draw(1)[0]); ims, ac, ps = [snap()], [], [frame(e)]; good = True
            for _ in range(2):
                v = np.array(e.block.position)-np.array(e.agent.position)+r.normal(size=2)*40
                g = (v/np.linalg.norm(v) if r.random() < .7 else r.normal(size=2))*r.uniform(20, 90); tgt = np.array(e.agent.position)+g
                for _ in range(50):                     # the controller of the environment, 5 control steps per action
                    a = e.k_p*(tgt-np.array(e.agent.position))-e.k_v*np.array(e.agent.velocity); e.agent.velocity += tuple(a*e.dt); e.space.step(e.dt)
                e.agent.velocity = (0, 0); e.block.velocity = (0, 0); e.block.angular_velocity = 0
                f = frame(e); good &= bool(np.all(f[:4] > 20) and np.all(f[:4] < 492)); ims.append(snap()); ac.append(g/90); ps.append(f)
            if good: I.append(ims); A.append(ac); P.append(ps)
        np.savez(f"{out}/play{part}.npz", i=np.array(I, np.uint8), a=np.array(A, np.float32), p=np.array(P)); P = np.array(P)
        print(part, "seconds", round(time.time()-t0), "share of steps that move the block", (np.linalg.norm(np.diff(P[:, :, 2:4], axis=1), axis=-1) > 2).mean(), flush=True)
    else:
        r = np.random.default_rng(902); pool, still = draw(3000), draw(6000); B = {}
        for t in TASKS:
            q = starts(30, t); qe = [draw(30, TASKS[t][0], np.repeat(q[i:i+1], 30, 0)) for i in range(30)]; ex = [(s := starts(40, t), draw(40, TASKS[t][0], s)) for _ in range(3)]
            B[t] = q, qe, im(q), im(np.concatenate(qe)), [(im(a), im(b)) for a, b in ex]
        np.save(f"{out}/bank.npy", np.array([pool, im(pool), still, im(still), B], object), allow_pickle=True); print("bank done", flush=True)
