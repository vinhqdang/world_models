"""The authors' frames and ours differ by a fixed faint shading (graphics card against software): 2.6 grey levels of 255, yet it moves the latent by a
quarter of its variance. Camera and floor do not move, so the difference is one picture, taken here as a median over frames. usage: shade.py FILE"""
from world import *
import world
if __name__ == "__main__":
    world.SHADE = 0; f = h5py.File(sys.argv[1], "r"); I = [o*201+k for o in range(40, 100) for k in (0, 100)]; D = np.median([f["pixels"][i].astype(int)-image(f["qpos"][i]) for i in I], 0); np.save(OUT+"/shade.npy", D.round().astype(np.int16)); world.SHADE = np.load(OUT+"/shade.npy")
    print("pixel gap left on other frames", np.mean([np.abs(image(f["qpos"][i]).astype(int)-f["pixels"][i]).mean() for i in range(0, 4020, 201)]).round(3))
