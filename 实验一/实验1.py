from collections import deque

# 定义状态：(猴子位置, 箱子位置, 是否在箱子上)
# 是否在箱子上：0 表示在地面，1 表示在箱子上

def monkey_banana(monkey_pos, banana_pos, box_pos):
    # 目标：猴子在箱子上且箱子在香蕉位置
    target_state = (banana_pos, banana_pos, 1)

    # BFS队列：(状态, 路径)
    start_state = (monkey_pos, box_pos, 0)
    queue = deque([(start_state, [])])
    visited = set([start_state])

    while queue:
        state, path = queue.popleft()
        m_pos, b_pos, on_box = state

        # 检查是否达到目标
        if (m_pos, b_pos, on_box) == target_state:
            return path + ["摘到香蕉！"]

        # 动作1: 猴子走到新位置（前提：在地面）
        for new_pos in ['A', 'B', 'C']:
            if new_pos != m_pos and on_box == 0:
                new_state = (new_pos, b_pos, 0)
                if new_state not in visited:
                    visited.add(new_state)
                    queue.append((new_state, path + [f"从 {m_pos} 走到 {new_pos}"]))

        # 动作2: 推动箱子到新位置（猴子必须在箱子所在位置且在地面）
        if m_pos == b_pos and on_box == 0:
            for new_pos in ['A', 'B', 'C']:
                if new_pos != b_pos:
                    new_state = (new_pos, new_pos, 0)
                    if new_state not in visited:
                        visited.add(new_state)
                        queue.append((new_state, path + [f"推动箱子从 {b_pos} 到 {new_pos}"]))

        # 动作3: 爬上箱子（猴子在箱子位置且在地面）
        if m_pos == b_pos and on_box == 0:
            new_state = (m_pos, b_pos, 1)
            if new_state not in visited:
                visited.add(new_state)
                queue.append((new_state, path + [f"爬上箱子"]))

        # 动作4: 爬下箱子（猴子在箱子上，且箱子位置不变）
        if on_box == 1:
            new_state = (m_pos, b_pos, 0)
            if new_state not in visited:
                visited.add(new_state)
                queue.append((new_state, path + [f"爬下箱子"]))

    return None  # 无解

# 获取用户输入
def get_valid_position(prompt):
    while True:
        pos = input(prompt).strip().upper()
        if pos in ['A', 'B', 'C']:
            return pos
        else:
            print("输入无效！请输入 A、B 或 C。")

monkey_pos = get_valid_position("请输入猴子初始位置 (A/B/C): ")
banana_pos = get_valid_position("请输入香蕉位置 (A/B/C): ")
box_pos = get_valid_position("请输入箱子初始位置 (A/B/C): ")

print("\n正在搜索解决方案...\n")

plan = monkey_banana(monkey_pos, banana_pos, box_pos)

if plan:
    print("找到行动计划：")
    for i, step in enumerate(plan, 1):
        print(f"{i}. {step}")
else:
    print("无法摘到香蕉。")