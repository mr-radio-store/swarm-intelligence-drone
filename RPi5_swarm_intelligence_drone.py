import random
import math
import cv2
import numpy as np
import matplotlib.pyplot as plt

# -----------------------
# Settings
# -----------------------
WIDTH, HEIGHT = 800, 600
NUM_DRONES = 25
NUM_OBSTACLES = 15
NUM_TERRAIN = 8
MAX_SPEED = 4
NEIGHBOR_RADIUS = 60
SEPARATION_RADIUS = 20
DRONE_COLOR = (255, 255, 0)  # BGR
OBSTACLE_COLOR = (0, 0, 255)
TERRAIN_COLOR = (0, 255, 0)
BG_COLOR = (10, 10, 30)
FPS = 60
NUM_FRAMES = 600
VIDEO_FILENAME = "drone_swarm_dynamic.mp4"
GRAPH_FILENAME = "swarm_tracking.png"

# Weights for swarm rules
ALIGN_WEIGHT = 0.05
COHESION_WEIGHT = 0.001
SEPARATION_WEIGHT = 0.02
OBSTACLE_AVOID_WEIGHT = 0.2
TERRAIN_AVOID_WEIGHT = 0.25
RANDOM_NOISE_WEIGHT = 0.05

# -----------------------
# Video writer setup
# -----------------------
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_out = cv2.VideoWriter(VIDEO_FILENAME, fourcc, FPS, (WIDTH, HEIGHT))

# -----------------------
# Drone class
# -----------------------
class Drone:
    def __init__(self):
        self.x = random.uniform(0, WIDTH)
        self.y = random.uniform(0, HEIGHT)
        self.vx = random.uniform(-2, 2)
        self.vy = random.uniform(-2, 2)
        self.acc_factor = random.uniform(0.5, 1.5)

    def move(self, drones, obstacles, terrain_zones):
        align_x = align_y = 0
        coh_x = coh_y = 0
        sep_x = sep_y = 0
        count = 0

        for d in drones:
            if d is self:
                continue
            dist = math.hypot(self.x - d.x, self.y - d.y)
            if dist < NEIGHBOR_RADIUS:
                align_x += d.vx
                align_y += d.vy
                coh_x += d.x
                coh_y += d.y
                count += 1
            if dist < SEPARATION_RADIUS:
                sep_x += self.x - d.x
                sep_y += self.y - d.y

        if count > 0:
            self.vx += (align_x / count - self.vx) * ALIGN_WEIGHT * self.acc_factor
            self.vy += (align_y / count - self.vy) * ALIGN_WEIGHT * self.acc_factor
            self.vx += (coh_x / count - self.x) * COHESION_WEIGHT * self.acc_factor
            self.vy += (coh_y / count - self.y) * COHESION_WEIGHT * self.acc_factor
            self.vx += sep_x * SEPARATION_WEIGHT * self.acc_factor
            self.vy += sep_y * SEPARATION_WEIGHT * self.acc_factor

        for obs in obstacles:
            dist = math.hypot(self.x - obs.x, self.y - obs.y)
            if dist < obs.radius + 15:
                avoid_strength = OBSTACLE_AVOID_WEIGHT * (1 / (dist + 0.1))
                self.vx += (self.x - obs.x) * avoid_strength
                self.vy += (self.y - obs.y) * avoid_strength

        for tx, ty, tw, th in terrain_zones:
            if tx < self.x < tx+tw and ty < self.y < ty+th:
                center_x = tx + tw/2
                center_y = ty + th/2
                self.vx += (self.x - center_x) * TERRAIN_AVOID_WEIGHT
                self.vy += (self.y - center_y) * TERRAIN_AVOID_WEIGHT

        self.vx += random.uniform(-1, 1) * RANDOM_NOISE_WEIGHT
        self.vy += random.uniform(-1, 1) * RANDOM_NOISE_WEIGHT

        speed = math.hypot(self.vx, self.vy)
        if speed > MAX_SPEED:
            self.vx = (self.vx / speed) * MAX_SPEED
            self.vy = (self.vy / speed) * MAX_SPEED

        self.x = (self.x + self.vx) % WIDTH
        self.y = (self.y + self.vy) % HEIGHT

    def draw(self, frame):
        cv2.circle(frame, (int(self.x), int(self.y)), 5, DRONE_COLOR, -1)

# -----------------------
# Obstacle class
# -----------------------
class Obstacle:
    def __init__(self):
        self.x = random.uniform(0, WIDTH)
        self.y = random.uniform(0, HEIGHT)
        self.vx = random.uniform(-1.5, 1.5)
        self.vy = random.uniform(-1.5, 1.5)
        self.radius = random.randint(10, 15)

    def move(self):
        if random.random() < 0.02:
            self.vx = random.uniform(-1.5, 1.5)
            self.vy = random.uniform(-1.5, 1.5)
        self.x = (self.x + self.vx) % WIDTH
        self.y = (self.y + self.vy) % HEIGHT

    def draw(self, frame):
        cv2.circle(frame, (int(self.x), int(self.y)), self.radius, OBSTACLE_COLOR, -1)

# -----------------------
# Initialize swarm
# -----------------------
drones = [Drone() for _ in range(NUM_DRONES)]
obstacles = [Obstacle() for _ in range(NUM_OBSTACLES)]

terrain_zones = []
for _ in range(NUM_TERRAIN):
    tx = random.randint(0, WIDTH-100)
    ty = random.randint(0, HEIGHT-100)
    terrain_zones.append((tx, ty, random.randint(60, 120), random.randint(60, 120)))

# -----------------------
# Tracking data
# -----------------------
avg_x = []
avg_y = []
avg_speed = []

# -----------------------
# Main simulation loop
# -----------------------
for _ in range(NUM_FRAMES):
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame[:] = BG_COLOR

    for tx, ty, tw, th in terrain_zones:
        cv2.rectangle(frame, (tx, ty), (tx+tw, ty+th), TERRAIN_COLOR, -1)

    for obs in obstacles:
        obs.move()
        obs.draw(frame)

    sum_x = sum_y = sum_speed = 0

    for d in drones:
        d.move(drones, obstacles, terrain_zones)
        d.draw(frame)
        sum_x += d.x
        sum_y += d.y
        sum_speed += math.hypot(d.vx, d.vy)

    # Save average position and speed
    avg_x.append(sum_x / NUM_DRONES)
    avg_y.append(sum_y / NUM_DRONES)
    avg_speed.append(sum_speed / NUM_DRONES)

    video_out.write(frame)

# -----------------------
# Save tracking graph
# -----------------------
plt.figure(figsize=(10,5))
plt.plot(avg_x, label='Average X')
plt.plot(avg_y, label='Average Y')
plt.plot(avg_speed, label='Average Speed')
plt.xlabel('Frame')
plt.ylabel('Value')
plt.title('Swarm Tracking')
plt.legend()
plt.tight_layout()
plt.savefig(GRAPH_FILENAME)
plt.close()

# -----------------------
# Cleanup
# -----------------------
video_out.release()
print(f"Video saved to {VIDEO_FILENAME}")
print(f"Graph saved to {GRAPH_FILENAME}")
