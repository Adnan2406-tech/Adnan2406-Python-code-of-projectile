# Python script to find all valid (v, elevation) solutions for each wind case
# Will output multiple solutions instead of forcing 2
import math
import numpy as np
import matplotlib.pyplot as plt


rho = 1.225
Cd = 0.47
m = 5.0
d = 0.11
A = math.pi*(d**2)/4
g = 9.8  # gravity

R_target = 1200.0
v_max = 450.0

# integration settings
DT = 0.03  # timestep
MAX_T = 200.0
X_TOL = 5.0  # tolerance for hitting target


def drag_acceleration(vx, vy, vz, wx, wy, wz):
    rvx = vx - wx
    rvy = vy - wy
    rvz = vz - wz
    rv = math.sqrt(rvx*rvx + rvy*rvy + rvz*rvz)
    if rv == 0:
        return 0.0,0.0,0.0
    Fd = 0.5 * rho * Cd * A * rv*rv
    ax = -Fd * rvx / (rv*m)
    ay = -Fd * rvy / (rv*m)
    az = -Fd * rvz / (rv*m)
    return ax, ay, az


def rk4_step(state, dt, wind):
    wx,wy,wz = wind
    def deriv(s):
        x,y,z,vx,vy,vz = s
        ax, ay, az = drag_acceleration(vx,vy,vz,wx,wy,wz)
        az -= g
        return np.array([vx,vy,vz,ax,ay,az])
    k1 = deriv(state)
    k2 = deriv(state + 0.5*dt*k1)
    k3 = deriv(state + 0.5*dt*k2)
    k4 = deriv(state + dt*k3)
    return state + (dt/6.0)*(k1+2*k2+2*k3+k4)


def simulate_until_land(v0, elev_deg, azim_deg, wind):
    elev = math.radians(elev_deg)
    azim = math.radians(azim_deg)
    vx0 = v0 * math.cos(elev) * math.cos(azim)
    vy0 = v0 * math.cos(elev) * math.sin(azim)
    vz0 = v0 * math.sin(elev)
    state = np.array([0.0,0.0,0.0,vx0,vy0,vz0])
    t = 0.0
    prev_state = state.copy()
    while t < MAX_T:
        prev_state = state.copy()
        state = rk4_step(state, DT, wind)
        t += DT
        x,y,z = state[0], state[1], state[2]
        if z < 0 and t>0.01:
            z1 = prev_state[2]; z2 = z
            frac = z1/(z1-z2) if z1-z2 !=0 else 0
            x_imp = prev_state[0] + frac*(state[0]-prev_state[0])
            y_imp = prev_state[1] + frac*(state[1]-prev_state[1])
            flight_time = t - DT + frac*DT
            return {'x': x_imp, 'y': y_imp, 't': flight_time}
    return None

def find_all_solutions(wind, azim_deg=0.0, v_steps=50, elev_steps=70):
    solutions = []
    v_candidates = np.linspace(50, v_max, v_steps)
    elev_candidates = np.linspace(1.0, 85.0, elev_steps)
    for v in v_candidates:
        for elev in elev_candidates:
            s = simulate_until_land(v, elev, azim_deg, wind)
            if s is not None and abs(s['x'] - R_target) <= X_TOL:
                if not any(abs(sol['v']-v)<1.0 and abs(sol['elev']-elev)<0.5 for sol in solutions):
                    solutions.append({'v': v, 'elev': elev, 'impact': s})
    return solutions
wind_cases = {
    'no_wind': (0,0,0),
    'headwind_5': (-5,0,0),
    'tailwind_5': (5,0,0),
    'updraft_5': (0,0,5),
    'downdraft_5': (0,0,-5),
}

all_results = {}
for name, w in wind_cases.items():
    sols = find_all_solutions(w)
    all_results[name] = sols
    print(f"{name}: {len(sols)} solutions found")
    for i, r in enumerate(sols,1):
        print(f"  Solution {i}: v={r['v']:.1f} m/s, elev={r['elev']:.1f} deg, impact_x={r['impact']['x']:.1f} m, t={r['impact']['t']:.2f} s")

plt.figure(figsize=(12,7))
for name, sols in all_results.items():
    for sol in sols:
        v = sol['v']; elev = sol['elev']; w = wind_cases[name]
        state = np.array([0.0,0.0,0.0,v*math.cos(math.radians(elev)),0,v*math.sin(math.radians(elev))])
        xs=[]; zs=[]
        while True:
            xs.append(state[0]); zs.append(state[2])
            state = rk4_step(state, DT, w)
            if state[2]<0: break
        plt.plot(xs,zs,label=f"{name} ({elev:.1f} deg)")
plt.axhline(0,color='black'); plt.axvline(R_target,color='red',linestyle='--')
plt.xlabel('x (m)'); plt.ylabel('z (m)'); plt.title('All valid trajectories for each wind case')
plt.legend(); plt.show()

print('Simulation complete. All valid solutions listed.')
