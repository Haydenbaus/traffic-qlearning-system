"""
Traffic Management System - Project Version

Features:
- Baseline fixed-timing traffic lights
- Baseline Greedy traffic lights
- Baseline Random action traffic lights
- AI system: Multi-agent Q-learning traffic lights
- Dynamic congestion-aware vehicle routing
- Emergency vehicles with priority handling
- Accident / blocked-intersection scenarios
- Performance metrics: Average wait time, Throughput, Queue length, Fairness (variance of wait times)
- Comparison experiment: baseline vs AI
- Experiments: multiple traffic levels + rush hour scenario
- Saved plots for both systems + a combined comparison plot
"""

import random
from collections import defaultdict
import heapq
import statistics

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np


# ==========================================================================
# PART 1: ENVIRONMENT
# ==========================================================================

class TrafficEnvironment:
    """
    Simulates a city grid with traffic lights and vehicles.
    Each intersection has its own agent
    """

    def __init__(self, grid_size=10, spawn_rate=0.3, light_class=None):
        self.grid_size = grid_size
        self.spawn_rate = spawn_rate

        # traffic lights
        if light_class is None:
            light_class = TrafficLightAgent
        self.traffic_lights = {
            (i, j): light_class(i, j, self)
            for i in range(grid_size)
            for j in range(grid_size)
        }

        # vehicles
        self.vehicles = []
        self.next_vehicle_id = 0

        # simulation time
        self.time_step = 0
        self.current_step = 0

        # stats
        self.total_wait_time = 0
        self.completed_vehicles = 0
        self.completed_wait_times = []  
        self.stats_history = {
            "avg_wait_time": [],
            "throughput": [],
            "queue_length": [],
        }

        # emergency & accident state
        self.emergency_requests = {}
        self.emergency_probability = 0.02
        self.blocked_intersections = {}

        # accident schedule
        center = (grid_size // 2, grid_size // 2)
        self.accident_events = [(200, center, 150)]

    # neighbor helper

    def get_neighbors(self, x, y):
        neighbors = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                neighbors.append(self.traffic_lights[(nx, ny)])
        return neighbors

    # emergency requests

    def clear_emergency_requests(self):
        self.emergency_requests.clear()

    def register_emergency_request(self, intersection, required_phase):
        self.emergency_requests[intersection] = required_phase

    def has_emergency_request(self, intersection):
        return self.emergency_requests.get(intersection)

    def update_emergency_requests(self):

        self.clear_emergency_requests()
        for v in self.vehicles:
            if isinstance(v, EmergencyVehicle) and v.current_intersection != v.destination:
                if not v.next_direction:
                    continue
                phase = "NS" if v.next_direction in ["N", "S"] else "EW"
                self.register_emergency_request(v.current_intersection, phase)

    # accidents

    def is_blocked(self, pos):
        """Return True if pos is currently blocked by an accident."""
        return pos in self.blocked_intersections

    def _update_accidents(self):
        """Start and end accidents according to schedule."""
        # start new accidents
        for start_time, position, duration in self.accident_events:
            if self.current_step == start_time:
                self.blocked_intersections[position] = self.current_step + duration

        # remove solved accidents
        expired = [
            pos for (pos, t) in self.blocked_intersections.items()
            if t <= self.current_step
        ]
        for pos in expired:
            del self.blocked_intersections[pos]

    # simulation steps

    def step(self):
        """Advance the whole environment by one time step."""
        self.time_step += 1
        self.current_step += 1

        self._update_accidents()
        self.update_emergency_requests()

        # update all lights
        for light in self.traffic_lights.values():
            light.step()

        # move vehicles
        self._move_vehicles()

        # spawn new vehicles
        self._spawn_vehicles()

        # update statistics
        self._update_statistics()

    # manage vehicles

    def _spawn_vehicles(self):
        """
        Spawn vehicles at random intersections with random destinations.
        Small fraction are emergency vehicles.
        """
        for _ in range(self.grid_size):
            if random.random() < self.spawn_rate:
                start = (
                    random.randrange(self.grid_size),
                    random.randrange(self.grid_size),
                )
                dest = (
                    random.randrange(self.grid_size),
                    random.randrange(self.grid_size),
                )
                if dest == start:
                    continue

                is_emergency = random.random() < self.emergency_probability
                if is_emergency:
                    v = EmergencyVehicle(self.next_vehicle_id, start, dest, self)
                else:
                    v = Vehicle(self.next_vehicle_id, start, dest, self)

                self.next_vehicle_id += 1
                self.vehicles.append(v)

    def _move_vehicles(self):
        finished = []
        for v in self.vehicles:
            if v.move():
                finished.append(v)
                self.completed_vehicles += 1
                self.total_wait_time += v.wait_time
                self.completed_wait_times.append(v.wait_time)

        for v in finished:
            self.vehicles.remove(v)

    # stats

    def _update_statistics(self):
        avg_wait = (
            self.total_wait_time / self.completed_vehicles
            if self.completed_vehicles
            else 0
        )
        throughput = (
            self.completed_vehicles / self.time_step
            if self.time_step
            else 0
        )
        queue_len = len(self.vehicles)

        self.stats_history["avg_wait_time"].append(avg_wait)
        self.stats_history["throughput"].append(throughput)
        self.stats_history["queue_length"].append(queue_len)

    # visualizations

    def get_visual_state(self):
        """
        Return light locations and phases for visualization.
        """
        lx, ly, lc = [], [], []
        for (x, y), light in self.traffic_lights.items():
            lx.append(x)
            ly.append(y)
            lc.append("green" if light.current_phase == "NS" else "red")
        return lx, ly, lc


# ==========================================================================
# PART 2: TRAFFIC LIGHT CONTROLLERS
# ==========================================================================

class TrafficLightAgent:
    """
    Q-learning agent controlling a single intersection.
    """

    def __init__(self, x, y, env):
        self.x = x
        self.y = y
        self.env = env

        # light state
        self.current_phase = "NS"
        self.time_in_phase = 0

        # Q-table
        self.q_table = defaultdict(lambda: [0.0, 0.0])  

        # learn rate
        self.learning_rate = 0.04
        self.discount_factor = 0.8
        self.epsilon = 0.75
        self.coord_weight = 0.0
        self.min_phase_time = 12

        self.state = None
        self.next_state = None
        self.last_action = None

    def get_light_state(self, direction):
        return "green" if self.current_phase == direction else "red"

    def _switch_phase(self):
        self.current_phase = "EW" if self.current_phase == "NS" else "NS"
        self.time_in_phase = 0

    def step(self):
        """
        One RL step for this traffic light:
        - observe new state
        - update Q-value from previous step
        - choose new action (with emergency override)
        - apply action
        """
        self.observe()

        # Q-learning update for previous (s, a)
        if self.state is not None and self.last_action is not None:
            reward = self.calculate_reward()
            self.learn(reward)

        # new action
        action = self._select_action()
        self.last_action = action

        # apply
        if action == 1:
            self._switch_phase()
        else:
            self.time_in_phase += 1

        self.state = self.next_state

    # state

    def _count_vehicles_in_direction(self, direction):
        count = 0
        for v in self.env.vehicles:
            if v.current_intersection == (self.x, self.y) and v.next_direction:
                if direction == "NS" and v.next_direction in ["N", "S"]:
                    count += 1
                if direction == "EW" and v.next_direction in ["E", "W"]:
                    count += 1
        return count

    def observe(self):
        """
        State representation:
          - Discretized NS queue level (0–4)
          - Discretized EW queue level (0–4)
          - Current phase ('NS' or 'EW')
          - Neighbor congestion bucket (0=low,1=med,2=high)
        """
        ns = self._count_vehicles_in_direction("NS")
        ew = self._count_vehicles_in_direction("EW")

        neighbors = self.env.get_neighbors(self.x, self.y)
        total = sum(
            n._count_vehicles_in_direction("NS")
            + n._count_vehicles_in_direction("EW")
            for n in neighbors
        )
        avg = total / len(neighbors) if neighbors else 0

        ns_level = min(ns // 5, 4)
        ew_level = min(ew // 5, 4)
        time_level = min(self.time_in_phase // 10, 5)
        neighbor_level = 0 if avg < 3 else (1 if avg < 8 else 2)

        self.next_state = (
            ns_level,
            ew_level,
            self.current_phase,
            time_level,
            neighbor_level,
        )

    # reward

    def _intersection_stats(self, pos):
        proceed = wait = 0
        for v in self.env.vehicles:
            if v.current_intersection == pos:
                if v.can_proceed:
                    proceed += 1
                else:
                    wait += 1
        return proceed, wait

    def calculate_reward(self):
        """
        reward = +0.1 * proceeding - 0.1 * waiting
        """
        local_p, local_w = self._intersection_stats((self.x, self.y))
        local_r = 0.1 * local_p - 0.1 * local_w
        return local_r  

    # action

    def _emergency_override(self):
        """
        Emergency vehicles still get priority: we don't nerf this because
        it's part of the project extension story.
        """
        req = self.env.has_emergency_request((self.x, self.y))
        if req is None:
            return None
        return 0 if req == self.current_phase else 1

    def _select_action(self):
        # min green time 
        if self.time_in_phase < self.min_phase_time:
            return 0  

        # emergency override
        override = self._emergency_override()
        if override is not None:
            return override

        # Greedy
        if random.random() < self.epsilon:
            return random.choice([0, 1])

        return int(np.argmax(self.q_table[self.next_state]))

    # Q-learning update

    def learn(self, reward):
        q_old = self.q_table[self.state][self.last_action]
        q_next = max(self.q_table[self.next_state])
        q_new = q_old + self.learning_rate * (
            reward + self.discount_factor * q_next - q_old
        )
        self.q_table[self.state][self.last_action] = q_new


class FixedTimingLightAgent:
    """
    Every intersection alternates NS/EW every 20 steps.
    """

    def __init__(self, x, y, env, cycle_length=20):
        self.x = x
        self.y = y
        self.env = env
        self.current_phase = "NS"
        self.time_in_phase = 0
        self.cycle_length = cycle_length

    def get_light_state(self, direction):
        return "green" if self.current_phase == direction else "red"

    def step(self):
        self.time_in_phase += 1
        if self.time_in_phase >= self.cycle_length:
            self.current_phase = "EW" if self.current_phase == "NS" else "NS"
            self.time_in_phase = 0


class RandomLightAgent:
    """
    Baseline 2: Random action selection controller.
    """

    def __init__(self, x, y, env, min_phase_time=5):
        self.x = x
        self.y = y
        self.env = env
        self.current_phase = "NS"
        self.time_in_phase = 0
        self.min_phase_time = min_phase_time

    def get_light_state(self, direction):
        return "green" if self.current_phase == direction else "red"

    def step(self):
        self.time_in_phase += 1

        # min green time
        if self.time_in_phase < self.min_phase_time:
            return

        # switching
        if random.random() < 0.5:
            self.current_phase = "EW" if self.current_phase == "NS" else "NS"
            self.time_in_phase = 0


class GreedyLightAgent:
    """
    Baseline 3: Greedy busiest direction controller.
    """

    def __init__(self, x, y, env, min_phase_time=8):
        self.x = x
        self.y = y
        self.env = env
        self.current_phase = "NS"
        self.time_in_phase = 0
        self.min_phase_time = min_phase_time

    def get_light_state(self, direction):
        return "green" if self.current_phase == direction else "red"

    def _count_vehicles_in_direction(self, direction):
        count = 0
        for v in self.env.vehicles:
            if v.current_intersection == (self.x, self.y) and v.next_direction:
                if direction == "NS" and v.next_direction in ["N", "S"]:
                    count += 1
                if direction == "EW" and v.next_direction in ["E", "W"]:
                    count += 1
        return count

    def step(self):
        self.time_in_phase += 1

        # min time
        if self.time_in_phase < self.min_phase_time:
            return

        # emergency override
        req = self.env.has_emergency_request((self.x, self.y))
        if req is not None:
            if req != self.current_phase:
                self.current_phase = "EW" if self.current_phase == "NS" else "NS"
                self.time_in_phase = 0
            return

        # Greedy choice from queues
        ns = self._count_vehicles_in_direction("NS")
        ew = self._count_vehicles_in_direction("EW")

        desired_phase = "NS" if ns >= ew else "EW"
        if desired_phase != self.current_phase:
            self.current_phase = desired_phase
            self.time_in_phase = 0


# ==========================================================================
# PART 3: VEHICLES
# ==========================================================================

class Vehicle:
    """
    Vehicle with dynamic congestion-aware routing.
    """

    def __init__(self, vid, start, dest, env):
        self.id = vid
        self.current_intersection = start
        self.destination = dest
        self.env = env

        self.congestion_weight = 0.3
        self.replan_interval = 20
        self.steps_since_replan = 0

        self.path = self._compute_path()
        self.path_index = 0

        self.wait_time = 0
        self.can_proceed = False
        self.next_direction = None
        self.is_emergency = False

        self._update_direction()

    # pathing

    def _compute_manhattan_path(self):
        path = [self.current_intersection]
        x, y = self.current_intersection
        dx, dy = self.destination
        while (x, y) != (dx, dy):
            if x < dx:
                x += 1
            elif x > dx:
                x -= 1
            elif y < dy:
                y += 1
            else:
                y -= 1
            path.append((x, y))
        return path

    def _compute_path(self):
        start = self.current_intersection
        goal = self.destination
        N = self.env.grid_size

        def neighbors(pos):
            x, y = pos
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < N and 0 <= ny < N:
                    if not self.env.is_blocked((nx, ny)):
                        yield (nx, ny)

        def cost(pos):
            # routing around congestion & accidents
            return 1 + self.congestion_weight * sum(
                v.current_intersection == pos for v in self.env.vehicles
            )

        dist = {start: 0}
        prev = {start: None}
        pq = [(0, start)]

        while pq:
            d, pos = heapq.heappop(pq)
            if pos == goal:
                break
            for nb in neighbors(pos):
                nd = d + cost(nb)
                if nb not in dist or nd < dist[nb]:
                    dist[nb] = nd
                    prev[nb] = pos
                    heapq.heappush(pq, (nd, nb))

        if goal not in dist:
            return self._compute_manhattan_path()

        path = []
        p = goal
        while p is not None:
            path.append(p)
            p = prev[p]
        return list(reversed(path))

    # movement

    def _update_direction(self):
        if self.path_index + 1 >= len(self.path):
            self.next_direction = None
            return
        x, y = self.path[self.path_index]
        nx, ny = self.path[self.path_index + 1]
        if nx > x:
            self.next_direction = "E"
        elif nx < x:
            self.next_direction = "W"
        elif ny > y:
            self.next_direction = "N"
        else:
            self.next_direction = "S"

    def move(self):
        if self.current_intersection == self.destination:
            return True

        self.steps_since_replan += 1
        if self.steps_since_replan >= self.replan_interval or self.wait_time > 10:
            self.path = self._compute_path()
            self.path_index = 0
            self._update_direction()
            self.steps_since_replan = 0

        light = self.env.traffic_lights[self.current_intersection]
        allow = (
            light.get_light_state("NS") == "green"
            if self.next_direction in ["N", "S"]
            else light.get_light_state("EW") == "green"
        )

        self.can_proceed = allow

        if allow:
            self.path_index += 1
            if self.path_index < len(self.path):
                self.current_intersection = self.path[self.path_index]
                self._update_direction()
            return self.current_intersection == self.destination
        else:
            self.wait_time += 1
            return False


class EmergencyVehicle(Vehicle):
    """
    Emergency responder: more frequent replanning and priority at lights.
    """

    def __init__(self, vid, start, dest, env):
        super().__init__(vid, start, dest, env)
        self.is_emergency = True
        self.replan_interval = 10


# ==========================================================================
# PART 4: PERFORMANCE EVALUATION
# ==========================================================================

class TrafficEvaluator:
    """
    Collects metrics, runs simulations, creates performance graphs and grid snapshots
    """

    def __init__(self, environment, label="system"):
        self.env = environment
        self.label = label

    def run_simulation(self, num_steps=5000, verbose=True):
        for step in range(num_steps):
            self.env.step()
            if verbose and step % 500 == 0:
                self.print_statistics(step)
        return self.get_final_statistics()

    def run_simulation_rush_hour(self, num_steps=3000, verbose=True):
        """
        Rush hour scenario: time-varying spawn rate.
        """
        for step in range(num_steps):
            # time-varying spawn_rate
            if step < num_steps // 3:
                self.env.spawn_rate = 0.1
            elif step < 2 * num_steps // 3:
                self.env.spawn_rate = 0.5
            else:
                self.env.spawn_rate = 0.3

            self.env.step()
            if verbose and step % 500 == 0:
                self.print_statistics(step)
        return self.get_final_statistics()

    def print_statistics(self, step):
        avg_wait = (
            self.env.total_wait_time / self.env.completed_vehicles
            if self.env.completed_vehicles
            else 0.0
        )
        print(f"\n[{self.label}] Step {step}:")
        print(f"  Active vehicles: {len(self.env.vehicles)}")
        print(f"  Completed: {self.env.completed_vehicles}")
        print(f"  Average wait time: {avg_wait:.2f} steps")

    def get_final_statistics(self):
        avg_wait = (
            self.env.total_wait_time / self.env.completed_vehicles
            if self.env.completed_vehicles
            else 0.0
        )
        throughput = (
            self.env.completed_vehicles / self.env.time_step
            if self.env.time_step
            else 0.0
        )
        final_queue = len(self.env.vehicles)

        if len(self.env.completed_wait_times) >= 2:
            fairness = statistics.variance(self.env.completed_wait_times)
        else:
            fairness = 0.0

        return {
            "label": self.label,
            "completed_vehicles": self.env.completed_vehicles,
            "average_wait_time": avg_wait,
            "throughput": throughput,
            "final_queue_length": final_queue,
            "fairness": fairness,
        }

    def plot_performance(self, filename):
        """
        Plot average wait time, throughput, and queue length over time.
        """
        steps = range(len(self.env.stats_history["avg_wait_time"]))
        avg_wait = self.env.stats_history["avg_wait_time"]
        throughput = self.env.stats_history["throughput"]
        queue_len = self.env.stats_history["queue_length"]

        plt.figure(figsize=(8, 5))
        plt.plot(steps, avg_wait, label="Average Wait Time")
        plt.plot(steps, throughput, label="Throughput")
        plt.plot(steps, queue_len, label="Queue Length")
        plt.xlabel("Time Step")
        plt.ylabel("Metric Value")
        plt.title(f"Performance Over Time ({self.label})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(filename)
        plt.close()

    def visualize_grid(self, filename):
        """
        Save a static snapshot of the grid (lights, vehicles, accidents)
        at the end of the simulation.
        """
        env = self.env
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_xlim(-1, env.grid_size)
        ax.set_ylim(-1, env.grid_size)
        ax.set_xticks(range(env.grid_size))
        ax.set_yticks(range(env.grid_size))
        ax.grid(True, zorder=1)

        # lights
        lx, ly, lc = env.get_visual_state()
        ax.scatter(lx, ly, s=80, c=lc, zorder=2)

        # vehicles
        reg_x, reg_y, em_x, em_y = [], [], [], []
        for v in env.vehicles:
            x, y = v.current_intersection
            if getattr(v, "is_emergency", False):
                em_x.append(x)
                em_y.append(y)
            else:
                reg_x.append(x)
                reg_y.append(y)

        if reg_x:
            ax.scatter(reg_x, reg_y, s=40, c="blue", marker="s", zorder=3)
        if em_x:
            ax.scatter(em_x, em_y, s=60, c="gold", marker="^", zorder=4)

        # blocked intersections
        blk_x, blk_y = [], []
        for (x, y) in env.blocked_intersections.keys():
            blk_x.append(x)
            blk_y.append(y)
        if blk_x:
            ax.scatter(blk_x, blk_y, s=120, c="black", marker="x", zorder=5)

        ax.set_title(
            f"Final Grid Snapshot ({self.label}) | Step {env.time_step} | Active Vehicles: {len(env.vehicles)}"
        )
        plt.tight_layout()
        plt.savefig(filename)
        plt.close()


# ==========================================================================
# PART 5: REAL TIME VISUALIZE
# ==========================================================================

def visualize(env, steps=500):
    """
    Real-time display of the decentralized multi-agent system.
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-1, env.grid_size)
    ax.set_ylim(-1, env.grid_size)
    ax.set_xticks(range(env.grid_size))
    ax.set_yticks(range(env.grid_size))
    ax.grid(True, zorder=1)

    # traffic lights
    light_scatter = ax.scatter([], [], s=80, zorder=2)

    # regular vehicles (blue squares)
    vehicle_scatter = ax.scatter([], [], s=40, c="blue", marker="s", zorder=3)

    # emergency vehicles (gold triangles)
    emergency_scatter = ax.scatter([], [], s=60, c="gold", marker="^", zorder=4)

    # blocked intersections (black X)
    blocked_scatter = ax.scatter([], [], s=120, c="black", marker="x", zorder=5)

    def update(frame):
        env.step()

        # lights
        lx, ly, lc = env.get_visual_state()
        light_scatter.set_offsets(np.column_stack((lx, ly)))
        light_scatter.set_color(lc)

        # vehicles: split normal vs emergency
        reg_x, reg_y, em_x, em_y = [], [], [], []
        for v in env.vehicles:
            x, y = v.current_intersection
            if getattr(v, "is_emergency", False):
                em_x.append(x)
                em_y.append(y)
            else:
                reg_x.append(x)
                reg_y.append(y)

        if reg_x:
            vehicle_scatter.set_offsets(np.column_stack((reg_x, reg_y)))
        else:
            vehicle_scatter.set_offsets(np.empty((0, 2)))

        if em_x:
            emergency_scatter.set_offsets(np.column_stack((em_x, em_y)))
        else:
            emergency_scatter.set_offsets(np.empty((0, 2)))

        # blocked intersections
        blk_x, blk_y = [], []
        for (x, y) in env.blocked_intersections.keys():
            blk_x.append(x)
            blk_y.append(y)
        if blk_x:
            blocked_scatter.set_offsets(np.column_stack((blk_x, blk_y)))
        else:
            blocked_scatter.set_offsets(np.empty((0, 2)))

        ax.set_title(f"Step {frame} | Active Vehicles: {len(env.vehicles)}")
        return light_scatter, vehicle_scatter, emergency_scatter, blocked_scatter

    anim = FuncAnimation(fig, update, frames=steps, interval=50, blit=False)
    plt.show()
    return anim


# ==========================================================================
# PART 6: COMPARISON PLOT 
# ==========================================================================

def plot_system_comparison(env_base, env_ai, filename="traffic_performance_comparison.png"):
    """
    Plot baseline vs AI metrics on the same figure and save to one file.
    """
    base_hist = env_base.stats_history
    ai_hist = env_ai.stats_history

    steps = range(len(base_hist["avg_wait_time"]))

    plt.figure(figsize=(10, 6))

    # average wait time
    plt.plot(steps, base_hist["avg_wait_time"], label="Baseline - Avg Wait", linestyle="-")
    plt.plot(steps, ai_hist["avg_wait_time"], label="AI - Avg Wait", linestyle="--")

    # throughput
    plt.plot(steps, base_hist["throughput"], label="Baseline - Throughput", linestyle="-.")
    plt.plot(steps, ai_hist["throughput"], label="AI - Throughput", linestyle=":")

    # queue length
    plt.plot(steps, base_hist["queue_length"], label="Baseline - Queue Length", linestyle="-.")
    plt.plot(steps, ai_hist["queue_length"], label="AI - Queue Length", linestyle=":")

    plt.xlabel("Time Step")
    plt.ylabel("Metric Value")
    plt.title("Baseline vs AI System Performance Over Time")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


# ==========================================================================
# PART 7: MAIN COMPARISON 
# ==========================================================================

def compare_systems(grid_size=10, spawn_rate=0.2, num_steps=3000):
    """
    Compare baseline fixed-timing lights vs AI.
    """

    print("TRAFFIC MANAGEMENT SYSTEM - COMPARISON EXPERIMENT")
    print("=" * 70)

    # baseline
    print("\n1. Testing BASELINE system ...")
    env_base = TrafficEnvironment(
        grid_size=grid_size,
        spawn_rate=spawn_rate,
        light_class=FixedTimingLightAgent,
    )
    evaluator_base = TrafficEvaluator(env_base, label="Baseline")
    stats_base = evaluator_base.run_simulation(num_steps=num_steps, verbose=False)
    evaluator_base.plot_performance("traffic_performance_baseline.png")
    evaluator_base.visualize_grid("traffic_grid_baseline.png")

    # AI
    print("\n2. Testing AI-based system ...")
    env_ai = TrafficEnvironment(
        grid_size=grid_size,
        spawn_rate=spawn_rate,
        light_class=TrafficLightAgent,
    )
    evaluator_ai = TrafficEvaluator(env_ai, label="AI (Q-learning)")
    stats_ai = evaluator_ai.run_simulation(num_steps=num_steps, verbose=False)
    evaluator_ai.plot_performance("traffic_performance_ai.png")
    evaluator_ai.visualize_grid("traffic_grid_ai.png")

    # combined plot
    plot_system_comparison(env_base, env_ai, filename="traffic_performance_comparison.png")

    # print for debug
    print("\n" + "=" * 70)
    print("RESULTS COMPARISON")
    print("=" * 70)

    def fmt(s):
        return f"{s:>15}"

    print(f"{'Metric':<25}{'Baseline':>15}{'AI System':>15}")
    print("-" * 55)

    base_avg_wait = f"{stats_base['average_wait_time']:.2f}"
    ai_avg_wait = f"{stats_ai['average_wait_time']:.2f}"
    base_throughput = f"{stats_base['throughput']:.4f}"
    ai_throughput = f"{stats_ai['throughput']:.4f}"
    base_fairness = f"{stats_base['fairness']:.2f}"
    ai_fairness = f"{stats_ai['fairness']:.2f}"

    print(f"{'Completed vehicles':<25}{fmt(stats_base['completed_vehicles'])}{fmt(stats_ai['completed_vehicles'])}")
    print(f"{'Average wait (steps)':<25}{fmt(base_avg_wait)}{fmt(ai_avg_wait)}")
    print(f"{'Throughput (veh/step)':<25}{fmt(base_throughput)}{fmt(ai_throughput)}")
    print(f"{'Final queue length':<25}{fmt(stats_base['final_queue_length'])}{fmt(stats_ai['final_queue_length'])}")
    print(f"{'Fairness (variance)':<25}{fmt(base_fairness)}{fmt(ai_fairness)}")

    print("\n✓ Comparison complete!")
    print("Saved plots:")
    print("  - traffic_performance_baseline.png")
    print("  - traffic_grid_baseline.png")
    print("  - traffic_performance_ai.png")
    print("  - traffic_grid_ai.png")
    print("  - traffic_performance_comparison.png")


# ==========================================================================
# PART 8: MORE EXPERIMENTS
# ==========================================================================

def run_extended_experiments(num_steps=3000, grid_size=5):
    """
    Run the experiment in these scenarios:
      1. Low traffic   (spawn_rate = 0.1)
      2. Medium traffic(spawn_rate = 0.3)
      3. High traffic  (spawn_rate = 0.5)
      4. Rush hour     (time-varying spawn rate)
    """

    controllers = [
        (FixedTimingLightAgent, "Fixed"),
        (RandomLightAgent, "Random"),
        (GreedyLightAgent, "Greedy"),
        (TrafficLightAgent, "AI"),
    ]

    levels = [
        ("Low", 0.1),
        ("Medium", 0.3),
        ("High", 0.5),
    ]

    print("\n==================== EXTENDED EXPERIMENTS ====================")

    # constant traffic scenarios
    for level_name, spawn in levels:
        print(f"\n--- Traffic Level: {level_name} (spawn_rate={spawn}) ---")
        for cls, name in controllers:
            env = TrafficEnvironment(
                grid_size=grid_size,
                spawn_rate=spawn,
                light_class=cls,
            )
            evaluator = TrafficEvaluator(env, label=f"{name}-{level_name}")
            stats = evaluator.run_simulation(num_steps=num_steps, verbose=False)
            print(
                f"{name:<8} | "
                f"completed={stats['completed_vehicles']:5d}, "
                f"avg_wait={stats['average_wait_time']:6.2f}, "
                f"throughput={stats['throughput']:.4f}, "
                f"fairness={stats['fairness']:7.2f}"
            )

    # time varying
    print("\n--- Rush Hour Scenario (time-varying spawn rate) ---")
    for cls, name in controllers:
        env = TrafficEnvironment(
            grid_size=grid_size,
            spawn_rate=0.1,  
            light_class=cls,
        )
        evaluator = TrafficEvaluator(env, label=f"{name}-RushHour")
        stats = evaluator.run_simulation_rush_hour(num_steps=num_steps, verbose=False)
        print(
            f"{name:<8} | "
            f"completed={stats['completed_vehicles']:5d}, "
            f"avg_wait={stats['average_wait_time']:6.2f}, "
            f"throughput={stats['throughput']:.4f}, "
            f"fairness={stats['fairness']:7.2f}"
        )

    print("\n✓ Extended experiments complete (see console output for summary).")


# ==========================================================================
# MAIN
# ==========================================================================

if __name__ == "__main__":
    # fixed timer baseline vs AI comparison 
    # compare_systems()

    # all baselines
    # run_extended_experiments()

    # real time demo, uncomment to see
    env_demo = TrafficEnvironment(grid_size=10, spawn_rate=0.3)
    visualize(env_demo, steps=2000)
