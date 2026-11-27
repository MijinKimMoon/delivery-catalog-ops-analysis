"""배달앱 머천트 카탈로그 운영 가상 데이터 생성기 (2025-07-01 ~ 2025-12-31)"""
import numpy as np, pandas as pd, os
rng = np.random.default_rng(7)
OUT = "data"
os.makedirs(OUT, exist_ok=True)
START, END = pd.Timestamp("2025-07-01"), pd.Timestamp("2025-12-31")
AI_PILOT = pd.Timestamp("2025-10-01")          # AI 이미지 사전검수 도입일
HOLIDAYS = {pd.Timestamp(d).date() for d in ["2025-08-15","2025-10-03","2025-10-06","2025-10-07","2025-10-08","2025-10-09","2025-12-25"]}

def is_bday(t): return t.dayofweek < 5 and t.date() not in HOLIDAYS
def to_open(t):
    """업무시간(평일 09~18시) 안으로 이동"""
    while True:
        if not is_bday(t) or t.hour >= 18:
            t = (t + pd.Timedelta(days=1)).normalize() + pd.Timedelta(hours=9); continue
        if t.hour < 9: t = t.normalize() + pd.Timedelta(hours=9)
        return t
def add_bmin(t, minutes):
    """업무시간 기준으로 minutes 분 더하기"""
    t = to_open(t)
    while minutes > 0:
        close = t.normalize() + pd.Timedelta(hours=18)
        left = (close - t).total_seconds() / 60
        if minutes <= left: return t + pd.Timedelta(minutes=minutes)
        minutes -= left; t = to_open(close)
    return t

def bhours(a, b):
    """a~b 사이의 업무시간(평일 09~18시) 시간 수"""
    if b <= a: return 0.0
    tot, d = 0.0, a.normalize()
    while d <= b:
        if is_bday(d):
            o, c = max(a, d + pd.Timedelta(hours=9)), min(b, d + pd.Timedelta(hours=18))
            if c > o: tot += (c - o).total_seconds() / 3600
        d += pd.Timedelta(days=1)
    return tot

GU = ["강남구","서초구","송파구","마포구","영등포구","관악구","성동구","광진구","용산구","강서구","노원구","은평구"]
CATS = ["치킨","한식","중식","피자","분식","카페·디저트","버거","일식·돈까스","족발·보쌈","샐러드","아시안"]
CAT_W = np.array([17,15,10,8,10,11,7,7,6,5,4], float); CAT_W /= CAT_W.sum()

# ---------------- 머천트 ----------------
N_M = 3000
onboard = np.where(rng.random(N_M) < .25,
                   START + pd.to_timedelta(rng.integers(0, 180, N_M), "D"),        # 기간 중 신규 입점
                   pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 1600, N_M), "D"))
onboard = pd.to_datetime(onboard)
tier = rng.choice(["개인","소형 프랜차이즈","대형 프랜차이즈"], N_M, p=[.62,.25,.13])
cat = rng.choice(CATS, N_M, p=CAT_W)
menu_cnt = np.where(tier == "대형 프랜차이즈", rng.integers(35, 90, N_M), rng.integers(8, 45, N_M))
digital = rng.beta(2, 2, N_M) + (tier != "개인") * .25        # 앱·포털 활용도
merchants = pd.DataFrame({
    "store_id": [f"S{i:05d}" for i in range(1, N_M+1)], "category": cat,
    "region": rng.choice(GU, N_M), "merchant_tier": tier,
    "onboard_date": onboard.date, "menu_count": menu_cnt,
})

# ---------------- 메뉴 카탈로그 ----------------
menu_rows = []
mid = 0
for i in range(N_M):
    new = onboard[i] >= START
    p_img = .93 if tier[i] == "대형 프랜차이즈" else .78 if tier[i] == "소형 프랜차이즈" else .62 - .12 * new
    for k in range(menu_cnt[i]):
        mid += 1
        has_img = rng.random() < p_img
        img_q = ("저해상도" if rng.random() < (.10 if tier[i] != "개인" else .24) else "양호") if has_img else "없음"
        has_desc = rng.random() < p_img - .1
        price = int(max(1000, rng.normal(14000, 6000)) // 500 * 500)
        # 이미지·설명이 있는 메뉴가 더 많이 팔림 (카탈로그 품질의 비즈니스 임팩트)
        base = rng.gamma(1.5, 12) * (1.8 if img_q == "양호" else 1.25 if img_q == "저해상도" else 1.0) * (1.2 if has_desc else 1)
        menu_rows.append((f"M{mid:06d}", merchants.store_id[i], f"메뉴{k+1:02d}", price, has_img, img_q,
                          has_desc, int(rng.integers(0, 6)), rng.random() < .04, int(rng.poisson(base))))
menus = pd.DataFrame(menu_rows, columns=["menu_id","store_id","menu_name","price","has_image","image_quality",
                                         "has_description","option_group_count","is_sold_out","orders_last_30d"])

# ---------------- 운영 담당자 ----------------
TEAM_SIZE = {"접수·분류":7,"내용 검수":16,"이미지 검수":6,"시스템 반영":11}
ag = []
n = 0
for team, size in TEAM_SIZE.items():
    for _ in range(size):
        n += 1
        hire = pd.Timestamp("2022-01-01") + pd.Timedelta(days=int(rng.integers(0, 1400)))
        if rng.random() < .22: hire = pd.Timestamp("2025-08-01") + pd.Timedelta(days=int(rng.integers(0, 60)))
        ag.append((f"A{n:03d}", team, hire.date(), round(float(rng.normal(1, .12)), 2)))
agents = pd.DataFrame(ag, columns=["agent_id","team","hire_date","_skill"])
team_agents = {t: agents.index[agents.team == t].to_numpy() for t in TEAM_SIZE}

# ---------------- 요청 유형 ----------------
# (비중, 평균 품목수, 내용검수 분/품목, 이미지 단계, 반영 분/품목, 기본 반려확률, SLA(업무시간 기준: 1일=9h), 단순반복 여부)
RT = {
 "메뉴 가격 변경":       (.22, 6, 1.2, False, 1.0, .05, 9, True),
 "품절·판매중지 처리":    (.11, 3, .8,  False, .6,  .02, 9, True),
 "영업시간·휴무일 변경":  (.10, 1, 3,   False, 3,   .03, 9, True),
 "메뉴 신규 등록":       (.18, 4, 4,   True,  3,   .16, 18, False),
 "메뉴 이미지 교체":      (.14, 5, 1,   True,  1.5, .14, 18, False),
 "메뉴 정보 수정(설명·옵션)": (.13, 4, 3.5, False, 2.5, .10, 18, False),
 "상점 정보 변경":        (.08, 1, 12,  False, 6,   .12, 18, False),
 "신규 입점 카탈로그 등록": (0,   30, 3,  True,  2,   .25, 27, False),
}
CH = ["머천트 앱","머천트 웹 포털","이메일","콜센터 전화"]
CH_REJ = {"머천트 앱":0,"머천트 웹 포털":.02,"이메일":.10,"콜센터 전화":.13}
REJ_CONTENT = ["필수 정보 누락","가격 정보 불일치","메뉴명·옵션 표기 오류","증빙 서류 미첨부"]
REJ_IMG = ["이미지 해상도 미달","이미지 비율·크기 규격 위반","텍스트·워터마크 포함 이미지","메뉴와 이미지 불일치"]

# 1) 요청 생성 (사장님들은 영업 전 오전, 브레이크타임, 마감 후 밤에 요청을 많이 넣음)
H_W = np.array([.3,.2,.1,.1,.1,.2,.5,1,2,4,6,6,5,5,6,6,5,4,4,5,6,5,3,1.5]); H_W /= H_W.sum()
reqs = []
days = pd.date_range(START, END, freq="D")
type_names = [k for k in RT if RT[k][0] > 0]
type_w = np.array([RT[k][0] for k in type_names]); type_w /= type_w.sum()
for d in days:
    dow_mult = [1.55, 1.15, 1.0, 1.0, 1.05, .55, .45][d.dayofweek]   # 주말 쌓인 요청이 월요일에 몰림
    season = 1.0 + (.25 if d.month == 12 else 0) + (.15 if d.month in (7, 8) else 0)  # 연말·여름 메뉴 개편
    n_req = rng.poisson(310 * dow_mult * season)
    ms = rng.integers(0, N_M, n_req)
    for i in ms:
        if onboard[i] > d: continue
        new_m = (d - onboard[i]).days <= 30
        rt = rng.choice(type_names, p=type_w)
        hour = int(rng.choice(24, p=H_W))
        ts = d + pd.Timedelta(hours=hour, minutes=int(rng.integers(0, 60)))
        reqs.append([i, rt, ts, new_m])
    # 신규 입점 머천트는 입점일에 카탈로그 등록 요청
for i in np.where(onboard >= START)[0]:
    reqs.append([i, "신규 입점 카탈로그 등록", onboard[i] + pd.Timedelta(hours=int(rng.integers(9, 20))), True])
reqs.sort(key=lambda r: r[2])

# 2) 일별 이미지 검수 부하 (병목 계산용)
img_load = pd.Series([r[2].date() for r in reqs if RT[r[1]][3]]).value_counts()
img_cap = img_load.median()
all_load = pd.Series([to_open(r[2]).date() for r in reqs]).value_counts(); all_cap = all_load.median()

rows, events, dup_rows = [], [], []
rid = 0
def pick_agent(team, ts):
    pool = team_agents[team]
    pool = pool[pd.to_datetime(agents.hire_date.values[pool]) <= ts]
    w = 1 / (agents._skill.values[pool])  # 단순화: 숙련자에게 약간 더 많이
    return rng.choice(pool, p=w / w.sum())

for (i, rt, ts, new_m) in reqs:
    rid += 1
    share, items_mu, c_min, need_img, r_min, rej_p, sla, simple = RT[rt]
    items = max(1, int(rng.poisson(items_mu))) if rt != "신규 입점 카탈로그 등록" else int(menu_cnt[i])
    if tier[i] == "대형 프랜차이즈" and rt in ("메뉴 가격 변경","메뉴 이미지 교체"): items = int(items * rng.uniform(3, 8))
    ch = rng.choice(CH, p=np.array([.55,.20,.15,.10]) * [1+digital[i], 1+digital[i]*.5, 1.6-digital[i], 1.6-digital[i]] /
                    (np.array([.55,.20,.15,.10]) * [1+digital[i], 1+digital[i]*.5, 1.6-digital[i], 1.6-digital[i]]).sum())
    has_att = (rng.random() < (.92 if ch.startswith("머천트") else .7)) if need_img else None
    ai = need_img and ts >= AI_PILOT and ch.startswith("머천트")   # AI 사전검수는 앱·포털 접수 건에만 적용
    rid_s = f"REQ{rid:06d}"
    t = ts; merchant_wait = 0.0; mw_b = 0.0; rework = 0; status = None; reason_final = ""; first_resp = None

    # 접수·분류
    a = pick_agent("접수·분류", ts)
    L = all_load.get(to_open(ts).date(), all_cap) / all_cap
    q = add_bmin(t, rng.exponential(25 * min(L, 2.0) ** 2.2))
    w0 = rng.gamma(2, 3 if ch.startswith("머천트") else 9) * agents._skill[a]
    end = add_bmin(q, w0)
    events.append((rid_s, "접수·분류", 1, agents.agent_id[a], ts, q, end, round(w0, 1), "통과", "")); t = end; first_resp = end

    # 첫 응답이 24시간 넘게 걸리면 머천트가 같은 요청을 다시 넣음 (중복 요청)
    if (first_resp - ts).total_seconds() / 3600 > 20 and rng.random() < .35:
        dup_rows.append((i, rt, ts + pd.Timedelta(hours=float(rng.uniform(20, 30))), ch, rid_s))

    stages = ["내용 검수"] + (["이미지 검수"] if need_img else []) + ["시스템 반영"]
    si, attempt = 0, {s: 0 for s in stages}
    while si < len(stages):
        st = stages[si]; attempt[st] += 1
        team = st
        a = pick_agent(team, t)
        skill = agents._skill[a] * (1.35 if pd.Timestamp(agents.hire_date[a]) >= pd.Timestamp("2025-08-01") else 1)
        if st == "이미지 검수":
            load = img_load.get(t.date(), img_cap) / img_cap
            wait = rng.exponential(170 * min(load, 2.0) ** 2.2 * (.3 if ai else 1))
            work = items * rng.uniform(2.5, 4.0) * skill * (.4 if ai else 1)
        elif st == "내용 검수":
            wait = rng.exponential(45 * min(all_load.get(to_open(t).date(), all_cap) / all_cap, 2.0) ** 2.2)
            work = items * c_min * rng.uniform(.7, 1.3) * skill
        else:
            wait = rng.exponential(30); work = items * r_min * rng.uniform(.7, 1.3) * skill
        s_start = add_bmin(t, wait); s_end = add_bmin(s_start, work)
        result, why = "통과", ""
        if st == "내용 검수":
            p = rej_p + CH_REJ[ch] + (.08 if new_m else 0) + (.04 if tier[i] == "개인" else 0)
            if rng.random() < p * (.6 ** (attempt[st]-1)):
                result = "보완 요청"
                why = rng.choice(REJ_CONTENT, p=[.38,.30,.20,.12] if ch.startswith("머천트") else [.50,.22,.16,.12])
        elif st == "이미지 검수":
            p = .20 + (.15 if has_att is False else 0) + (.06 if tier[i] == "개인" else 0)
            if ai: p *= .3
            if rng.random() < p * (.6 ** (attempt[st]-1)):
                result = "보완 요청"; why = rng.choice(REJ_IMG, p=[.42,.25,.18,.15])
        else:
            err = .015 * (3 if skill > 1.25 else 1) * (1 + items / 40)
            if rng.random() < err: result, why = "반영 오류", "반영 후 머천트 오류 신고(재작업)"
        events.append((rid_s, st, attempt[st], agents.agent_id[a], t, s_start, s_end, round(work, 1), result, why))
        t = s_end
        if result == "보완 요청":
            rework += 1
            if rework >= 3 or rng.random() < .08 * rework:
                status, reason_final = ("머천트 취소" if rng.random() < .5 else "최종 반려"), why; break
            mw = rng.gamma(1.6, 14)                       # 머천트가 보완해서 다시 제출할 때까지 걸린 시간
            merchant_wait += mw; mw_b += bhours(t, t + pd.Timedelta(hours=mw)); t = t + pd.Timedelta(hours=mw)
            continue
        if result == "반영 오류":
            rework += 1; continue                         # 반영 단계 재작업
        si += 1
    if status is None: status = "완료"
    lead = (t - ts).total_seconds() / 3600
    internal = bhours(ts, t) - mw_b       # 플랫폼 측 처리시간 (업무시간 기준, 머천트 보완 대기 제외)
    rows.append((rid_s, merchants.store_id[i], rt, ch, ts, items, has_att, ai, new_m,
                 first_resp, t, status, reason_final, rework, round(lead, 1), round(merchant_wait, 1),
                 round(internal, 1), sla, (internal <= sla) if status == "완료" else None, simple, False, ""))

# 중복 요청: 접수 단계에서 바로 '중복 종료'
for (i, rt, ts, ch, orig) in dup_rows:
    if ts > END + pd.Timedelta(days=1): continue
    rid += 1; rid_s = f"REQ{rid:06d}"
    a = pick_agent("접수·분류", ts); s = add_bmin(ts, rng.exponential(40)); w0 = rng.uniform(3, 8); e = add_bmin(s, w0)
    events.append((rid_s, "접수·분류", 1, agents.agent_id[a], ts, s, e, round(w0, 1), "중복 종료", f"{orig}와 중복"))
    rows.append((rid_s, merchants.store_id[i], rt, ch, ts, 0, None, False, False, e, e, "중복 종료", "",
                 0, round((e-ts).total_seconds()/3600, 1), 0, round(bhours(ts, e), 1),
                 RT[rt][6], None, RT[rt][7], True, orig))

req = pd.DataFrame(rows, columns=["request_id","store_id","request_type","request_channel","submitted_at","item_count",
    "has_attachment","ai_precheck_applied","is_new_merchant","first_response_at","closed_at","status","final_reject_reason",
    "rework_count","lead_time_hours","merchant_wait_hours","internal_business_hours","sla_business_hours","sla_met",
    "is_simple_repetitive_type","is_duplicate","duplicate_of"])
req = req.sort_values("submitted_at").reset_index(drop=True)
ev = pd.DataFrame(events, columns=["request_id","stage","attempt_no","agent_id","queued_at","started_at","ended_at","work_minutes","result","reason"])
ev["queue_wait_business_hours"] = [round(bhours(a, b), 2) for a, b in zip(ev.queued_at, ev.started_at)]
ev = ev.sort_values(["request_id","started_at"]).reset_index(drop=True)
ev.insert(0, "event_id", [f"E{i:07d}" for i in range(1, len(ev)+1)])
agents = agents.drop(columns="_skill")

for name, df in [("merchant_requests", req), ("request_stage_logs", ev), ("merchants", merchants),
                 ("menu_items", menus), ("ops_agents", agents)]:
    df.to_csv(f"{OUT}/{name}.csv", index=False, encoding="utf-8-sig"); print(name, df.shape)
