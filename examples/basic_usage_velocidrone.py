"""
Velocidrone AOS 5.5 example: fly a hover with the Betaflight-style stack.

Vehicle: VelocidroneMultirotor (Velocidrone AOS 5.5 params + frame aero).
Controller: VelocidroneBetaflight (gyro -> PID -> quad-X mixer -> motor speeds).
"""

import numpy as np

from rotorpy.environments import Environment
from rotorpy.vehicles.velocidrone_multirotor import VelocidroneMultirotor
from rotorpy.vehicles.velocidrone_params import velocidrone_quad_params
from rotorpy.controllers.velocidrone_betaflight import VelocidroneBetaflight
from rotorpy.trajectories.hover_traj import HoverTraj

quad_params = velocidrone_quad_params()
print(f"Velocidrone model {quad_params['vd_model_id']}: "
      f"mass={quad_params['mass']:.3f} kg, "
      f"rpm=[{quad_params['rotor_speed_min']:.0f}, "
      f"{quad_params['rotor_speed_max']:.0f}]")

sim_instance = Environment(vehicle=VelocidroneMultirotor(quad_params),
                           controller=VelocidroneBetaflight(quad_params),
                           trajectory=HoverTraj(),
                           sim_rate=100)

rotor_hover = float(np.sqrt(quad_params["mass"] * 9.81
                            / (4.0 * quad_params["k_eta"])))
x0 = {"x": np.array([0, 0, 0]),
      "v": np.zeros(3,),
      "q": np.array([0, 0, 0, 1]),  # [i,j,k,w]
      "w": np.zeros(3,),
      "wind": np.array([0, 0, 0]),
      "rotor_speeds": np.full(4, rotor_hover)}
sim_instance.vehicle.initial_state = x0

results = sim_instance.run(t_final=5,
                           use_mocap=False,
                           terminate=False,
                           plot=False,
                           plot_mocap=False,
                           plot_estimator=False,
                           plot_imu=False,
                           animate_bool=False,
                           animate_wind=False,
                           verbose=True,
                           fname=None)

print("final position:", results["state"]["x"][-1])
print("final rotor speeds:", results["state"]["rotor_speeds"][-1])
