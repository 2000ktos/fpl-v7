import os
import requests
import pandas as pd
import numpy as np
import json
import math
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo

PITCH_API_KEY = os.getenv("PITCH_API_KEY", "pk_live_6Vy-DgBM2e7dHVqkAxFduFaZQaZRU4C6uPvbGhtpm88")
PITCH_CACHE_FILE = "pitchapi_cache_v10.json"

# ==============================================================================
# USTAWIENIA NPxG / NPxGA
# ==============================================================================
# Tryb tymczasowy: NPxG = xG oraz NPxGA = xGA (do czasu naprawy danych NPxG w Understat).
#   "xg"   -> NPxG = xG,  NPxGA = xGA   (obecnie)
#   "calc" -> NPxG/NPxGA wyliczone przez skrypt (PitchAPI / karne z FPL) - dalej liczone w tle
NPXG_SOURCE = "xg"

# WKLEJ TUTAJ DANE Z UNDERSTAT (tabela ligowa EPL, kolumny NPxG oraz NPxGA).
# Wpisy mają PIERWSZEŃSTWO nad NPXG_SOURCE - po wklejeniu cały plik (xGD, FDR, xPts,
# planer, chipy, BUK...) przelicza się na danych z Understat. Kluby bez wpisu zostają w trybie powyżej.
# Format:  "Klub": (NPxG, NPxGA),
# Klucz = skrót FPL ("ARS") albo pełna nazwa jak w Understat ("Arsenal", "Manchester City").
UNDERSTAT_NPXG = {
    # "ARS": (22.10, 12.45),
    # "Manchester City": (25.00, 17.00),
}

# ==============================================================================
# USTAWIENIA FDR (wskaźnik trudności rywala)
# ==============================================================================
# "v2"     = nowy model: siła klubów z korektą o terminarz i skurczeniem do średniej, trudność w PUNKTACH FPL
#            osobno dla ataku (MID/FWD) i obrony (DEF/GKP), skala 1-5, dom/wyjazd wchodzi do modelu (bez "+1 za wyjazd").
# "legacy" = poprzedni system (klasy z rankingu kwartylowego 1-4, wyjazd = +1 klasy)
FDR_MODEL = "v2"

# --- parametry modelu v2 ---
FDR_ETA = None                  # czynnik gospodarza na stronę (gole u siebie / na wyjeździe = ETA^2). None = z wyników sezonu (z przybliżeniem do 1.12)
FDR_CV_XG = None                # zmienność xG drużyny w meczu (CV). None = zmierz z danych kolejka po kolejce (jeśli się nie da: 0.58)
FDR_TAU = 0.07                  # trwała "ponad-xG" przewaga/słabość (bramkarz, wykończenie), względnie. Do skalibrowania backtestem
FDR_THRESHOLDS = (0.15, 0.40)   # progi klas w punktach FPL na mecz: |Δ|<0.15 -> 3; 0.15..0.40 -> 2 lub 4; >0.40 -> 1 lub 5
FDR_K_ATTACK = None             # bazowe punkty ofensywne MID/FWD na mecz. None = z tabeli graczy (fallback 1.6)
FDR_RHO_MIN = 0.25              # minimalny współczynnik zaufania do ocen (zabezpieczenie na początku sezonu)
FDR_MIN_MATCHES = 6             # poniżej tylu meczów na klub: bez korekty o terminarz, oceny mocno skurczone (FDR_RHO_MIN)

# --- tylko tryb "legacy" ---
# Siła obrony/ataku rywala = (1 - w) * (xG-owa wartość na mecz) + w * (faktyczne gole na mecz). 0.0 = czyste xGA / NPxG.
FDR_GOALS_WEIGHT = 0.25
# True = dawny skokowy mnożnik "stylu" z PPDA (x0.85 / x0.90 / x1.05 / x1.20) w FDR Atak.
FDR_USE_PPDA_MOD = False

SCRIPT_VERSION = "2026-12-11 | FDR v2 (5 klas) | NPxG = xG"
print(f"[generate.py] wersja: {SCRIPT_VERSION} | FDR_MODEL={FDR_MODEL} | NPXG_SOURCE={NPXG_SOURCE}")

# ==============================================================================
# MODUŁ PPDA / OPPDA / NPxG / NPxGA — Żywe dane z PitchAPI (z lokalnym cache)
# ==============================================================================
def _unwrap_json(payload):
    if isinstance(payload, dict) and "data" in payload and payload["data"] is not None:
        return payload["data"]
    return payload

def _deep_find_num(obj, target_keys):
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_norm = str(k).lower().replace("-", "_").replace(" ", "_").strip()
            if k_norm in target_keys and v is not None and not isinstance(v, (dict, list)):
                try:
                    return float(str(v).split()[0])
                except (TypeError, ValueError):
                    pass
        for v in obj.values():
            res = _deep_find_num(v, target_keys)
            if res is not None:
                return res
    elif isinstance(obj, list):
        for item in obj:
            res = _deep_find_num(item, target_keys)
            if res is not None:
                return res
    return None

def _extract_two_sides(payload):
    unwrapped = _unwrap_json(payload)
    if isinstance(unwrapped, dict):
        if isinstance(unwrapped.get("teams"), list) and len(unwrapped["teams"]) >= 2:
            return unwrapped["teams"][0], unwrapped["teams"][1]
        if "home" in unwrapped and "away" in unwrapped:
            return unwrapped["home"], unwrapped["away"]
        if isinstance(unwrapped.get("home_team"), dict) and isinstance(unwrapped.get("away_team"), dict):
            return unwrapped["home_team"], unwrapped["away_team"]
    elif isinstance(unwrapped, list) and len(unwrapped) == 2 and isinstance(unwrapped[0], dict):
        return unwrapped[0], unwrapped[1]
    return None, None

def _map_pitch_team_to_short(pitch_name, teams_df):
    aliases = {
        "manchester city": "MCI", "man city": "MCI",
        "manchester united": "MUN", "man utd": "MUN",
        "tottenham hotspur": "TOT", "tottenham": "TOT", "spurs": "TOT",
        "nottingham forest": "NFO", "nottm forest": "NFO", "nott m forest": "NFO",
        "brighton hove albion": "BHA", "brighton and hove albion": "BHA", "brighton": "BHA",
        "afc bournemouth": "BOU", "bournemouth": "BOU",
        "newcastle united": "NEW", "newcastle": "NEW",
        "leeds united": "LEE", "leeds": "LEE",
        "ipswich town": "IPS", "ipswich": "IPS",
        "hull city": "HUL", "hull": "HUL",
        "coventry city": "COV", "coventry": "COV",
        "aston villa": "AVL", "crystal palace": "CRY",
        "arsenal": "ARS", "brentford": "BRE", "chelsea": "CHE",
        "everton": "EVE", "fulham": "FUL", "liverpool": "LIV", "sunderland": "SUN",
    }
    clean = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", norm_txt(pitch_name))).strip()
    if clean in aliases:
        return aliases[clean]
    for _, r in teams_df.iterrows():
        fpl_n = norm_txt(r["name"])
        if fpl_n and (fpl_n in clean or clean in fpl_n):
            return str(r["short_name"]).strip()
    return None

def _extract_shots_from_pitch_json(sh_json):
    """Rozpakowuje strzały z data.periods[].shots oraz data.shots."""
    sh_raw = _unwrap_json(sh_json)
    out = []
    if isinstance(sh_raw, dict):
        if isinstance(sh_raw.get("periods"), list):
            for p in sh_raw["periods"]:
                if isinstance(p, dict) and isinstance(p.get("shots"), list):
                    out.extend(p["shots"])
        if not out and isinstance(sh_raw.get("shots"), list):
            out.extend(sh_raw["shots"])
    elif isinstance(sh_raw, list):
        out.extend(sh_raw)
    return [s for s in out if isinstance(s, dict)]

def pobierz_dane_pitch_api(teams_df, df_catalog):
    klub_wynik = {}
    player_npxg_map = {}
    player_pen_att_map = {}

    if not PITCH_API_KEY or "KLUCZ" in PITCH_API_KEY:
        print("BŁĄD PitchAPI: nie wklejono poprawnego klucza API w PITCH_API_KEY!")
        return klub_wynik, player_npxg_map, player_pen_att_map

    api_headers = {"X-API-KEY": PITCH_API_KEY}
    base_url = "https://api.pitchapi.dev/v1"

    cache = {}
    if os.path.exists(PITCH_CACHE_FILE):
        try:
            with open(PITCH_CACHE_FILE, "r", encoding="utf-8") as f:
                cache = json.load(f)
        except Exception:
            cache = {}

    try:
        # 1. Znajdź właściwą angielską Premier League (weryfikując kluby z FPL)
        r_lg = requests.get(f"{base_url}/leagues", headers=api_headers, timeout=15)
        if r_lg.status_code != 200:
            print(f"BŁĄD PitchAPI /leagues: HTTP {r_lg.status_code} -> {r_lg.text[:250]}")
            return klub_wynik, player_npxg_map, player_pen_att_map

        lg_raw = _unwrap_json(r_lg.json())
        lg_list = lg_raw if isinstance(lg_raw, list) else (lg_raw.get("leagues", []) if isinstance(lg_raw, dict) else [])

        cand_leagues = [
            lg for lg in lg_list
            if isinstance(lg, dict) and "premier league" in str(lg.get("name", "")).lower()
        ]
        def _lg_priority(lg):
            blob = json.dumps(lg, ensure_ascii=False).lower()
            name_exact = str(lg.get("name", "")).lower().strip() == "premier league"
            if "england" in blob or "united kingdom" in blob or '"eng"' in blob:
                return (0, 0 if name_exact else 1)
            return (1, 0 if name_exact else 1)

        cand_leagues.sort(key=_lg_priority)

        pl_id = None
        target_season = "2026/2027"
        matches = []

        for lg in cand_leagues:
            cid = lg.get("id")
            if not cid:
                continue
            pl_seasons = lg.get("seasons", [])
            cand_season = "2026/2027"
            if isinstance(pl_seasons, list) and pl_seasons:
                s_names = [str(s.get("name", s) if isinstance(s, dict) else s) for s in pl_seasons]
                for pref in ("2026/2027", "2026/27", "2026-2027"):
                    if pref in s_names:
                        cand_season = pref
                        break
                else:
                    cand_season = s_names[0]

            cand_matches = []
            r_m = requests.get(
                f"{base_url}/leagues/{cid}/matches",
                params={"season": cand_season},
                headers=api_headers,
                timeout=20
            )
            if r_m.status_code == 200:
                raw_m = _unwrap_json(r_m.json())
                cand_matches = raw_m if isinstance(raw_m, list) else (raw_m.get("matches", raw_m.get("fixtures", [])) if isinstance(raw_m, dict) else [])
            if not cand_matches:
                r_m2 = requests.get(f"{base_url}/leagues/{cid}/matches", headers=api_headers, timeout=20)
                if r_m2.status_code == 200:
                    raw_m2 = _unwrap_json(r_m2.json())
                    cand_matches = raw_m2 if isinstance(raw_m2, list) else (raw_m2.get("matches", raw_m2.get("fixtures", [])) if isinstance(raw_m2, dict) else [])

            epl_hits = 0
            for m_chk in cand_matches[:15]:
                if not isinstance(m_chk, dict):
                    continue
                h_o = m_chk.get("home_team", m_chk.get("home", {}))
                a_o = m_chk.get("away_team", m_chk.get("away", {}))
                hn = h_o.get("name", "") if isinstance(h_o, dict) else str(m_chk.get("home_name", h_o or ""))
                an = a_o.get("name", "") if isinstance(a_o, dict) else str(m_chk.get("away_name", a_o or ""))
                if _map_pitch_team_to_short(hn, teams_df) or _map_pitch_team_to_short(an, teams_df):
                    epl_hits += 1

            if epl_hits >= 2:
                pl_id = cid
                target_season = cand_season
                matches = cand_matches
                break

        if not pl_id:
            print("BŁĄD PitchAPI: nie znaleziono angielskiej Premier League.")
            return klub_wynik, player_npxg_map, player_pen_att_map

        played_matches = []
        for m in matches:
            if not isinstance(m, dict):
                continue
            mid = m.get("id")
            st = str(m.get("status", "")).lower().strip()
            fin = m.get("finished")
            sc_h = m.get("score_home", m.get("home_score"))
            if sc_h is None and isinstance(m.get("score"), dict):
                sc_h = m["score"].get("home")
            m_date = str(m.get("date", m.get("utc_date", m.get("time_utc", m.get("kickoff", m.get("start_time", ""))))))[:10]
            if not mid:
                continue
            if len(m_date) == 10 and m_date[4] == "-" and m_date < "2026-08-01":
                continue
            is_played = (
                (fin is True)
                or (st in ("played", "finished", "ft", "completed", "full_time"))
                or (sc_h is not None and st not in ("not_started", "scheduled", "upcoming", "postponed", "cancelled", "ns"))
            )
            if is_played:
                played_matches.append(m)

        print(f"   PitchAPI: Premier League ({pl_id}, {target_season}) -> rozegranych meczów: {len(played_matches)}.")

        to_fetch = [m for m in played_matches if str(m["id"]) not in cache]
        if to_fetch:
            import time as _time
            print(f"   PitchAPI: pobieranie statystyk dla {len(to_fetch)} nowych meczów (z obsługą limitu zapytań)...")

            def _get_with_retry(url):
                for attempt in range(5):
                    try:
                        _time.sleep(0.35)
                        resp = requests.get(url, headers=api_headers, timeout=20)
                        if resp.status_code == 200:
                            return resp
                        if resp.status_code == 429:
                            retry_after = resp.headers.get("Retry-After")
                            wait_s = float(retry_after) + 1.0 if (retry_after and retry_after.isdigit()) else min(62.0, 12.0 * (attempt + 1))
                            _time.sleep(wait_s)
                            continue
                        if resp.status_code in (500, 502, 503, 504):
                            _time.sleep(2.0 * (attempt + 1))
                            continue
                        return resp
                    except Exception:
                        _time.sleep(1.5 * (attempt + 1))
                return None

            def _fetch_match_bundle(m_obj):
                mid = str(m_obj["id"])
                h_obj = m_obj.get("home_team") or m_obj.get("home") or m_obj.get("homeTeam") or {}
                a_obj = m_obj.get("away_team") or m_obj.get("away") or m_obj.get("awayTeam") or {}
                if not h_obj and isinstance(m_obj.get("teams"), list) and len(m_obj["teams"]) >= 2:
                    h_obj, a_obj = m_obj["teams"][0], m_obj["teams"][1]

                h_name = h_obj.get("name", "") if isinstance(h_obj, dict) else str(m_obj.get("home_name", h_obj or ""))
                a_name = a_obj.get("name", "") if isinstance(a_obj, dict) else str(m_obj.get("away_name", a_obj or ""))
                h_id_pitch = h_obj.get("id") if isinstance(h_obj, dict) else m_obj.get("home_team_id")
                a_id_pitch = a_obj.get("id") if isinstance(a_obj, dict) else m_obj.get("away_team_id")

                sh_h = _map_pitch_team_to_short(h_name, teams_df)
                sh_a = _map_pitch_team_to_short(a_name, teams_df)

                # A) Advanced -> PPDA
                ppda_h, ppda_a = None, None
                r_adv = _get_with_retry(f"{base_url}/matches/{mid}/advanced")
                if r_adv is None or r_adv.status_code != 200:
                    return mid, None, None

                adv_json = r_adv.json()
                t0, t1 = _extract_two_sides(adv_json)
                if isinstance(t0, dict) and isinstance(t1, dict):
                    id0 = t0.get("team_id") or (t0.get("team", {}).get("id") if isinstance(t0.get("team"), dict) else None)
                    id1 = t1.get("team_id") or (t1.get("team", {}).get("id") if isinstance(t1.get("team"), dict) else None)
                    n0 = t0.get("team", {}).get("name", t0.get("name", "")) if isinstance(t0.get("team"), dict) else t0.get("name", "")
                    n1 = t1.get("team", {}).get("name", t1.get("name", "")) if isinstance(t1.get("team"), dict) else t1.get("name", "")
                    s0 = _map_pitch_team_to_short(n0, teams_df) if n0 else None
                    s1 = _map_pitch_team_to_short(n1, teams_df) if n1 else None
                    if (h_id_pitch is not None and id1 == h_id_pitch and id0 == a_id_pitch) or (sh_h and sh_a and s1 == sh_h and s0 == sh_a):
                        t0, t1 = t1, t0
                        n0, n1 = n1, n0
                        s0, s1 = s1, s0
                    if not sh_h:
                        sh_h = s0 or _map_pitch_team_to_short(h_name, teams_df)
                    if not sh_a:
                        sh_a = s1 or _map_pitch_team_to_short(a_name, teams_df)
                    ppda_h = _deep_find_num(t0, {"ppda"})
                    ppda_a = _deep_find_num(t1, {"ppda"})

                # B) Shots -> wszystkie strzały i wyłącznie prawdziwe rzuty karne
                r_sh = _get_with_retry(f"{base_url}/matches/{mid}/shots")
                if r_sh is None or r_sh.status_code != 200:
                    return mid, None, None

                shots_list = []
                pen_cnt_shots = [0, 0]
                sum_npxg_shots = [0.0, 0.0]
                pen_shot_sample = None

                sh_arr = _extract_shots_from_pitch_json(r_sh.json())
                for s in sh_arr:
                    xg_s = float(s.get("expected_goals", s.get("xg", 0.0)) or 0.0)
                    sit_raw = str(s.get("situation") or s.get("shot_type") or s.get("type") or s.get("sub_type") or "").lower().strip()
                    sit_tok = re.sub(r"[^a-z_]", "", sit_raw)
                    is_pen_s = (s.get("is_penalty") is True) or (sit_tok in ("penalty", "penalty_kick", "pen", "pk"))
                    is_og = (s.get("is_own_goal") is True) or (sit_tok in ("own_goal", "owngoal"))
                    if is_og:
                        continue

                    if is_pen_s and pen_shot_sample is None:
                        pen_shot_sample = f"{s.get('player', {}).get('name', '')}: xg={xg_s}, sit={sit_raw}, is_pen={s.get('is_penalty')}"

                    p_obj = s.get("player", {})
                    p_name = p_obj.get("name", "") if isinstance(p_obj, dict) else str(s.get("player_name", p_obj or ""))
                    t_s_id = s.get("team_id") or (s.get("team", {}).get("id") if isinstance(s.get("team"), dict) else None)
                    t_s_name = s.get("team_name") or (s.get("team", {}).get("name") if isinstance(s.get("team"), dict) else "")
                    is_home_s = s.get("is_home")

                    side_idx = None
                    if is_home_s is True or (h_id_pitch is not None and t_s_id == h_id_pitch):
                        side_idx = 0
                    elif is_home_s is False or (a_id_pitch is not None and t_s_id == a_id_pitch):
                        side_idx = 1
                    elif t_s_name:
                        sh_shot_t = _map_pitch_team_to_short(t_s_name, teams_df)
                        if sh_shot_t and sh_shot_t == sh_h:
                            side_idx = 0
                        elif sh_shot_t and sh_shot_t == sh_a:
                            side_idx = 1

                    if side_idx is not None:
                        if is_pen_s:
                            pen_cnt_shots[side_idx] += 1
                        else:
                            sum_npxg_shots[side_idx] += xg_s

                    if p_name:
                        shots_list.append({
                            "p": p_name,
                            "sh_team": sh_h if side_idx == 0 else (sh_a if side_idx == 1 else ""),
                            "npxg": 0.0 if is_pen_s else xg_s,
                            "pen_att": 1 if is_pen_s else 0
                        })

                if not sh_h or not sh_a:
                    return mid, None, None

                return mid, {
                    "teams": [
                        {"short": sh_h, "ppda": ppda_h, "npxg": round(sum_npxg_shots[0], 4), "pen_taken": pen_cnt_shots[0]},
                        {"short": sh_a, "ppda": ppda_a, "npxg": round(sum_npxg_shots[1], 4), "pen_taken": pen_cnt_shots[1]},
                    ],
                    "shots": shots_list
                }, pen_shot_sample

            logged_pen = False
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(_fetch_match_bundle, m) for m in to_fetch]
                for fut in as_completed(futures):
                    try:
                        mid_res, entry, pen_samp = fut.result()
                        if entry:
                            cache[mid_res] = entry
                        if not logged_pen and pen_samp:
                            print(f"   PitchAPI PENALTY SAMPLE: {pen_samp}")
                            logged_pen = True
                    except Exception:
                        pass

            try:
                with open(PITCH_CACHE_FILE, "w", encoding="utf-8") as f:
                    json.dump(cache, f, ensure_ascii=False)
            except Exception:
                pass

        # 3. Agregacja klubów (PPDA, OPPDA, karne wykonane i sprokurowane)
        agg_clubs = {}
        agg_players_raw = {}

        for m in played_matches:
            entry = cache.get(str(m["id"]))
            if not entry or "teams" not in entry or len(entry["teams"]) != 2:
                continue
            for idx_side in (0, 1):
                me = entry["teams"][idx_side]
                opp = entry["teams"][1 - idx_side]
                sh = me["short"]
                rec = agg_clubs.setdefault(sh, {
                    "m": 0, "ppda_sum": 0.0, "ppda_cnt": 0,
                    "oppda_sum": 0.0, "oppda_cnt": 0,
                    "npxg_sum": 0.0, "npxga_sum": 0.0,
                    "pen_taken": 0, "pen_conceded": 0
                })
                rec["m"] += 1
                if me["ppda"] is not None:
                    rec["ppda_sum"] += me["ppda"]
                    rec["ppda_cnt"] += 1
                if opp["ppda"] is not None:
                    rec["oppda_sum"] += opp["ppda"]
                    rec["oppda_cnt"] += 1
                rec["npxg_sum"] += float(me.get("npxg") or 0.0)
                rec["npxga_sum"] += float(opp.get("npxg") or 0.0)
                rec["pen_taken"] += int(me.get("pen_taken") or 0)
                rec["pen_conceded"] += int(opp.get("pen_taken") or 0)

            for s in entry.get("shots", []):
                key_p = (norm_txt(s["p"]), s.get("sh_team", ""))
                pr = agg_players_raw.setdefault(key_p, {"npxg": 0.0, "pen_att": 0})
                pr["npxg"] += float(s["npxg"])
                pr["pen_att"] += int(s["pen_att"])

        for sh, rec in agg_clubs.items():
            klub_wynik[sh] = {
                "matches": rec["m"],
                "PPDA": round(rec["ppda_sum"] / rec["ppda_cnt"], 2) if rec["ppda_cnt"] > 0 else 11.0,
                "OPPDA": round(rec["oppda_sum"] / rec["oppda_cnt"], 2) if rec["oppda_cnt"] > 0 else 11.0,
                "NPxG": round(rec["npxg_sum"], 2),
                "NPxGA": round(rec["npxga_sum"], 2),
                "pen_taken": rec["pen_taken"],
                "pen_conceded": rec["pen_conceded"],
            }

        # Mapowanie piłkarzy PitchAPI -> FPL ID
        norm_full_map = df_catalog["player"].map(norm_txt)
        norm_web_map = df_catalog["web_name"].map(norm_txt)
        for (p_norm, sh_t), vals in agg_players_raw.items():
            if not p_norm:
                continue
            p_alt = p_norm.replace("dj", "d")
            cand = df_catalog[norm_full_map.isin([p_norm, p_alt]) | norm_web_map.isin([p_norm, p_alt])]
            if len(cand) > 1 and sh_t:
                cand_t = cand[cand["team_short"] == sh_t]
                if len(cand_t) >= 1:
                    cand = cand_t
            if len(cand) == 1:
                eid = int(cand.index[0])
                player_npxg_map[eid] = player_npxg_map.get(eid, 0.0) + vals["npxg"]
                player_pen_att_map[eid] = player_pen_att_map.get(eid, 0) + vals["pen_att"]

        for check_sh in ("ARS", "MCI", "SUN"):
            if check_sh in klub_wynik:
                print(f"   PitchAPI CHECK ({check_sh}): {klub_wynik[check_sh]}")
        print(f"PitchAPI: załadowano pełne dane 90-min dla {len(klub_wynik)} klubów oraz NPxG dla {len(player_npxg_map)} piłkarzy.")
    except Exception as e:
        print(f"Ostrzeżenie PitchAPI ({type(e).__name__}: {e}) — używam wartości awaryjnych.")

    return klub_wynik, player_npxg_map, player_pen_att_map
def norm_txt(s):
    s = str(s or '').lower().strip()
    repl = {
        'ß': 'ss', 'ø': 'o', 'ł': 'l', 'đ': 'd', 'ð': 'd',
        'ı': 'i', 'æ': 'ae', 'œ': 'oe', 'þ': 'th'
    }
    for k, v in repl.items():
        s = s.replace(k, v)
    s = unicodedata.normalize('NFD', s)
    return ''.join(ch for ch in s if unicodedata.category(ch) != 'Mn')

def safe_num_col(df, col, default=0.0):
    if col in df.columns:
        return pd.to_numeric(df[col], errors='coerce').fillna(default)
    return pd.Series(default, index=df.index, dtype=float)

updated_at = datetime.now(ZoneInfo("Europe/Warsaw")).strftime("%Y-%m-%d %H:%M")
headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

print("1/5 Pobieranie aktualnych danych z oficjalnego FPL API...")
r_base = requests.get("https://fantasy.premierleague.com/api/bootstrap-static/", headers=headers, timeout=25)
r_base.raise_for_status()
base_data = r_base.json()

r_fix = requests.get("https://fantasy.premierleague.com/api/fixtures/", headers=headers, timeout=25)
r_fix.raise_for_status()
fixtures_raw = r_fix.json()

elements_df = pd.DataFrame(base_data['elements'])
teams_df = pd.DataFrame(base_data['teams'])
events_df = pd.DataFrame(base_data['events'])
fixtures_df = pd.DataFrame(fixtures_raw)

id_to_team = dict(zip(teams_df['id'], teams_df['name']))
id_to_short = dict(zip(teams_df['id'], teams_df['short_name']))
pos_map = {1: 'GKP', 2: 'DEF', 3: 'MID', 4: 'FWD'}

next_ev = events_df[events_df['is_next'] == True]
if not next_ev.empty:
    next_gw_num = int(next_ev['id'].iloc[0])
else:
    curr_ev = events_df[events_df['is_current'] == True]
    next_gw_num = min(int(curr_ev['id'].iloc[0]) + 1, 38) if not curr_ev.empty else 1


# POBIERANIE FORMY Z OSTATNICH 5 ZAKOŃCZONYCH KOLEJEK (L5)

finished_gw_ids = sorted(events_df[events_df['finished'] == True]['id'].astype(int).tolist())
curr_ev_l5 = events_df[events_df['is_current'] == True]
curr_gw_id = int(curr_ev_l5['id'].iloc[0]) if not curr_ev_l5.empty else None

is_fin_l5 = (fixtures_df['finished'] == True)
if 'finished_provisional' in fixtures_df.columns:
    is_fin_l5 = is_fin_l5 | (fixtures_df['finished_provisional'] == True)

teams_played_curr_gw = set()
if curr_gw_id and curr_gw_id not in finished_gw_ids:
    curr_fin_fix = fixtures_df[(fixtures_df['event'] == curr_gw_id) & is_fin_l5]
    if not curr_fin_fix.empty:
        teams_played_curr_gw = set(curr_fin_fix['team_h'].dropna().astype(int)).union(
            set(curr_fin_fix['team_a'].dropna().astype(int))
        )

base_l5_gws = finished_gw_ids[-5:] if finished_gw_ids else []
live_l5_gws = (finished_gw_ids + [curr_gw_id])[-5:] if teams_played_curr_gw else base_l5_gws
l5_gws = live_l5_gws
all_hist_gws = sorted(set(finished_gw_ids).union({curr_gw_id} if teams_played_curr_gw else set()))

if teams_played_curr_gw:
    l5_label = f"GW{live_l5_gws[0]}–GW{live_l5_gws[-1]} (live)" if len(live_l5_gws) >= 2 else f"GW{live_l5_gws[0]} (live)"
else:
    l5_label = f"GW{base_l5_gws[0]}–GW{base_l5_gws[-1]}" if len(base_l5_gws) >= 2 else (f"GW{base_l5_gws[0]}" if base_l5_gws else "Brak")
print(f"2/5 Pobieranie historii meczowej ({len(all_hist_gws)} kolejek z API, okno L5: {l5_label})...")

gw_live_raw = {}
sess = requests.Session()
for gw_id in all_hist_gws:
    gw_live_raw[gw_id] = {}
    try:
        r_live = sess.get(f"https://fantasy.premierleague.com/api/event/{gw_id}/live/", headers=headers, timeout=20)
        r_live.raise_for_status()
        for el in r_live.json().get('elements', []):
            eid = int(el['id'])
            st = el.get('stats', {})
            dc_val = st.get('defensive_contribution', None)
            if dc_val is None:
                dc_val = (
                    int(st.get('clearances_blocks_interceptions', 0) or 0)
                    + int(st.get('tackles', 0) or 0)
                    + int(st.get('recoveries', 0) or 0)
                )
            gw_live_raw[gw_id][eid] = {
                'min': int(st.get('minutes', 0) or 0),
                'xg': float(st.get('expected_goals', 0.0) or 0.0),
                'xa': float(st.get('expected_assists', 0.0) or 0.0),
                'pen_att': int(st.get('penalties_scored', 0) or 0) + int(st.get('penalties_missed', 0) or 0),
                'dc': int(dc_val or 0),
                'sv': int(st.get('saves', 0) or 0),
                'bon': int(st.get('bonus', 0) or 0),
                'yc': int(st.get('yellow_cards', 0) or 0),
                'rc': int(st.get('red_cards', 0) or 0),
            }
    except Exception as e:
        print(f"Ostrzeżenie: nie udało się pobrać kolejki GW{gw_id} ({e})")

fin_fix_all = fixtures_df[is_fin_l5 & fixtures_df['event'].notna()].copy()
if not fin_fix_all.empty:
    fin_fix_all['event'] = fin_fix_all['event'].astype(int)

club_l5_matches = {}
for tid_i in teams_df['id'].astype(int):
    p_gws_t = live_l5_gws if tid_i in teams_played_curr_gw else base_l5_gws
    if not p_gws_t or fin_fix_all.empty:
        club_l5_matches[tid_i] = 0
    else:
        cnt_m = len(fin_fix_all[(fin_fix_all['event'].isin(p_gws_t)) & ((fin_fix_all['team_h'] == tid_i) | (fin_fix_all['team_a'] == tid_i))])
        club_l5_matches[tid_i] = max(cnt_m, 1)

l5_stats = {}
player_gw_hist = {}
eid_to_tid = dict(zip(elements_df['id'].astype(int), elements_df['team'].astype(int)))
for eid, tid in eid_to_tid.items():
    p_gws = live_l5_gws if tid in teams_played_curr_gw else base_l5_gws
    rec = {'min': 0, 'xg': 0.0, 'xa': 0.0, 'played': 0, 'starts_l5': 0, 'subs_l5': 0, 'last_min': 0}
    for gw_id in p_gws:
        g_rec = gw_live_raw.get(gw_id, {}).get(eid, {})
        m_gw = g_rec.get('min', 0)
        rec['min'] += m_gw
        rec['xg'] += g_rec.get('xg', 0.0)
        rec['xa'] += g_rec.get('xa', 0.0)
        if m_gw > 0:
            rec['played'] += 1
        if m_gw >= 46:
            rec['starts_l5'] += 1
        elif m_gw > 0:
            rec['subs_l5'] += 1
        if gw_id == p_gws[-1]:
            rec['last_min'] = m_gw
    l5_stats[eid] = rec

    hist_list = []
    for gw_id in all_hist_gws:
        if eid in gw_live_raw.get(gw_id, {}):
            hist_list.append((gw_id, gw_live_raw[gw_id][eid]))
    player_gw_hist[eid] = hist_list

# ==============================================================================
# 1. TABELA PIŁKARZY (z DefCon, Saves, Bonus, BPS, Kartkami, Statusami i SFG)
# ==============================================================================
df_p = pd.DataFrame()
df_p['id'] = elements_df['id'].astype(int)
df_p['player'] = (elements_df['first_name'].astype(str) + " " + elements_df['second_name'].astype(str)).str.strip()
df_p['web_name'] = elements_df['web_name'].astype(str).str.strip()
df_p['team'] = elements_df['team'].map(id_to_team)
df_p['team_short'] = elements_df['team'].map(id_to_short)
df_p['team_id'] = elements_df['team'].astype(int)
df_p['apps'] = safe_num_col(elements_df, 'starts', 0).astype(int)
df_p['min'] = safe_num_col(elements_df, 'minutes', 0).astype(int)
df_p['G'] = safe_num_col(elements_df, 'goals_scored', 0).astype(int)
df_p['A'] = safe_num_col(elements_df, 'assists', 0).astype(int)
df_p['xG'] = safe_num_col(elements_df, 'expected_goals', 0.0)
df_p_indexed = df_p.set_index('id')
ppda_baza, pitch_player_npxg, pitch_player_pen_att = pobierz_dane_pitch_api(teams_df, df_p_indexed)
fpl_pen_missed = dict(zip(df_p['id'], safe_num_col(elements_df, 'penalties_missed', 0).astype(int)))

def _calc_player_npxg(row):
    eid = int(row['id'])
    xg_fpl = float(row['xG'])
    # Liczba karnych z PitchAPI (strzelone + niestrzelone), z zabezpieczeniem przez penalties_missed z FPL API
    pen_cnt = max(pitch_player_pen_att.get(eid, 0), fpl_pen_missed.get(eid, 0))
    if pen_cnt > 0:
        return round(max(0.0, xg_fpl - pen_cnt * 0.78), 2)
    if eid in pitch_player_npxg and pitch_player_npxg[eid] > 0:
        return min(xg_fpl, round(pitch_player_npxg[eid], 2))
    return round(xg_fpl, 2)

# NPxG_calc = wartość wyliczona (PitchAPI / karne) - liczona zawsze, NPxG = wartość używana w całym pliku
df_p['NPxG_calc'] = df_p.apply(_calc_player_npxg, axis=1)
df_p['NPxG'] = df_p['NPxG_calc'] if NPXG_SOURCE == "calc" else df_p['xG']

df_p['xA'] = safe_num_col(elements_df, 'expected_assists', 0.0)
df_p['xGChain'] = (
    safe_num_col(elements_df, 'expected_goal_involvements', 0.0)
    if 'expected_goal_involvements' in elements_df.columns
    else (df_p['xG'] + df_p['xA'])
)
df_p['xG90'] = np.where(df_p['min'] > 0, (df_p['xG'] / df_p['min']) * 90.0, 0.0)
df_p['xA90'] = np.where(df_p['min'] > 0, (df_p['xA'] / df_p['min']) * 90.0, 0.0)
df_p['Pozycja'] = elements_df['element_type'].map(pos_map)
df_p['Posiadanie'] = safe_num_col(elements_df, 'selected_by_percent', 0.0) / 100.0
df_p['Cena'] = safe_num_col(elements_df, 'now_cost', 0.0) / 10.0

# Nowe kolumny analityczne z FPL API (DefCon, Obrony, Bonus, BPS, Kartki)
if 'defensive_contribution' in elements_df.columns:
    df_p['DefCon'] = safe_num_col(elements_df, 'defensive_contribution', 0).astype(int)
else:
    cbi = safe_num_col(elements_df, 'clearances_blocks_interceptions', 0)
    tck = safe_num_col(elements_df, 'tackles', 0)
    rec = safe_num_col(elements_df, 'recoveries', 0)
    df_p['DefCon'] = np.where(df_p['Pozycja'] == 'DEF', cbi + tck, cbi + tck + rec).astype(int)

df_p['DefCon90'] = np.where(df_p['min'] > 0, (df_p['DefCon'] / df_p['min']) * 90.0, 0.0)
df_p['Obrony'] = safe_num_col(elements_df, 'saves', 0).astype(int)
df_p['Saves90'] = np.where(df_p['min'] > 0, (df_p['Obrony'] / df_p['min']) * 90.0, 0.0)
df_p['Bonus'] = safe_num_col(elements_df, 'bonus', 0).astype(int)
df_p['BPS'] = safe_num_col(elements_df, 'bps', 0).astype(int)
df_p['Bonus90'] = np.where(df_p['min'] > 0, (df_p['Bonus'] / df_p['min']) * 90.0, 0.0)
df_p['BPS90'] = np.where(df_p['min'] > 0, (df_p['BPS'] / df_p['min']) * 90.0, 0.0)
df_p['ZK'] = safe_num_col(elements_df, 'yellow_cards', 0).astype(int)
df_p['CzK'] = safe_num_col(elements_df, 'red_cards', 0).astype(int)

# Flagi dostępności / kontuzji oraz stałe fragmenty gry
df_p['status'] = elements_df['status'].fillna('a').astype(str) if 'status' in elements_df.columns else 'a'
df_p['news'] = elements_df['news'].fillna('').astype(str) if 'news' in elements_df.columns else ''

def calc_chance(row):
    raw = row.get('chance_of_playing_next_round', None)
    st = str(row.get('status', 'a') or 'a')
    if pd.notna(raw):
        return int(float(raw))
    if st == 'a':
        return 100
    if st in ('i', 's', 'u', 'n'):
        return 0
    return 50

df_p['chance'] = elements_df.apply(calc_chance, axis=1).astype(int)
pen_ord = safe_num_col(elements_df, 'penalties_order', 0)
cor_ord = safe_num_col(elements_df, 'corners_and_indirect_freekicks_order', 0)
dfk_ord = safe_num_col(elements_df, 'direct_freekicks_order', 0)
df_p['is_pen'] = (pen_ord == 1).astype(int)
df_p['is_setp'] = ((cor_ord == 1) | (dfk_ord == 1)).astype(int)

# Statystyki z ostatnich 5 kolejek (L5)
df_p['min_l5'] = df_p['id'].map(lambda i: l5_stats.get(int(i), {}).get('min', 0)).astype(int)
df_p['played_l5'] = df_p['id'].map(lambda i: l5_stats.get(int(i), {}).get('played', 0)).astype(int)
df_p['starts_l5'] = df_p['id'].map(lambda i: l5_stats.get(int(i), {}).get('starts_l5', 0)).astype(int)
df_p['subs_l5'] = df_p['id'].map(lambda i: l5_stats.get(int(i), {}).get('subs_l5', 0)).astype(int)
df_p['last_min'] = df_p['id'].map(lambda i: l5_stats.get(int(i), {}).get('last_min', 0)).astype(int)
df_p['xg_l5'] = df_p['id'].map(lambda i: l5_stats.get(int(i), {}).get('xg', 0.0)).astype(float)
df_p['xa_l5'] = df_p['id'].map(lambda i: l5_stats.get(int(i), {}).get('xa', 0.0)).astype(float)
df_p['club_l5_m'] = df_p['team_id'].map(lambda t: club_l5_matches.get(int(t), 0)).astype(int)

df_players = df_p[df_p['min'] > 0].copy()
max_price_slider = round(max(16.0, float(df_p['Cena'].max()) + 1.0), 1)

df_all_catalog = df_p[['player', 'web_name', 'team', 'team_short', 'Pozycja', 'Cena', 'status', 'chance', 'news']].copy()
df_all_catalog['Cena'] = df_all_catalog['Cena'].round(1)

catalog_norm_map = {norm_txt(row['player']): row['player'] for _, row in df_all_catalog.iterrows()}
def resolve_official_name(name):
    if not name:
        return ""
    n = norm_txt(name)
    for cand in [n, n.replace('dj', 'd')]:
        if cand in catalog_norm_map:
            return catalog_norm_map[cand]
    for cand in [n, n.replace('dj', 'd')]:
        for k, v in catalog_norm_map.items():
            if cand in k:
                return v
    return name

# ==============================================================================
# 2. TABELA PREMIER LEAGUE
# ==============================================================================
print("3/5 Przeliczanie Tabeli Premier League, Median i wskaźników FDR...")

is_fin = (fixtures_df['finished'] == True)
if 'finished_provisional' in fixtures_df.columns:
    is_fin = is_fin | (fixtures_df['finished_provisional'] == True)

finished_fix = fixtures_df[
    is_fin &
    (fixtures_df['team_h_score'].notna()) &
    (fixtures_df['team_a_score'].notna())
].copy()

xg_by_team = df_p.groupby('team_id')['xG'].sum().to_dict()
npxg_by_team = df_p.groupby('team_id')['NPxG'].sum().to_dict()
gkp_df = elements_df[(elements_df['element_type'] == 1) & (safe_num_col(elements_df, 'minutes', 0) > 0)].copy()
gkp_df['xgc_f'] = safe_num_col(gkp_df, 'expected_goals_conceded', 0.0)
gkp_df['min_f'] = safe_num_col(gkp_df, 'minutes', 0.0)
gkp_agg = gkp_df.groupby('team').agg({'xgc_f': 'sum', 'min_f': 'sum'})
gkp_xgc90_map = np.where(gkp_agg['min_f'] > 0, (gkp_agg['xgc_f'] / gkp_agg['min_f']) * 90.0, 1.4)
team_id_to_xga90 = dict(zip(gkp_agg.index, gkp_xgc90_map))

def _resolve_understat_overrides(raw, teams_df):
    """Zamienia UNDERSTAT_NPXG na {skrót_FPL: (NPxG|None, NPxGA|None)}. Klucz: skrót FPL lub pełna nazwa klubu."""
    out = {}
    shorts = {str(s).strip().upper(): str(s).strip() for s in teams_df['short_name']}
    for key, val in (raw or {}).items():
        k = str(key).strip()
        short = shorts.get(k.upper()) or _map_pitch_team_to_short(k, teams_df)
        if not short:
            print(f"   UWAGA UNDERSTAT_NPXG: nie rozpoznano klubu '{k}' - wpis pominięty.")
            continue
        try:
            if isinstance(val, dict):
                v_np, v_npa = val.get('NPxG'), val.get('NPxGA')
            else:
                v_np, v_npa = val
            v_np = None if v_np is None else float(v_np)
            v_npa = None if v_npa is None else float(v_npa)
        except (TypeError, ValueError):
            print(f"   UWAGA UNDERSTAT_NPXG: zły format wartości dla '{k}' (oczekiwano (NPxG, NPxGA)) - wpis pominięty.")
            continue
        out[short] = (v_np, v_npa)
    return out

understat_ovr = _resolve_understat_overrides(UNDERSTAT_NPXG, teams_df)
if NPXG_SOURCE not in ("xg", "calc"):
    print(f"   UWAGA: NPXG_SOURCE='{NPXG_SOURCE}' nieznane - używam trybu 'xg'.")
    NPXG_SOURCE = "xg"

clubs_rows = []
matched_ppda = 0
for _, t_row in teams_df.iterrows():
    tid = int(t_row['id'])
    tname = str(t_row['name']).strip()
    skrot = str(t_row['short_name']).strip()

    h_m = finished_fix[finished_fix['team_h'] == tid]
    a_m = finished_fix[finished_fix['team_a'] == tid]

    m_cnt = len(h_m) + len(a_m)
    wins = int((h_m['team_h_score'] > h_m['team_a_score']).sum() + (a_m['team_a_score'] > a_m['team_h_score']).sum())
    draws = int((h_m['team_h_score'] == h_m['team_a_score']).sum() + (a_m['team_a_score'] == a_m['team_h_score']).sum())
    loses = m_cnt - wins - draws
    goals = int(h_m['team_h_score'].sum() + a_m['team_a_score'].sum()) if m_cnt > 0 else 0
    ga = int(h_m['team_a_score'].sum() + a_m['team_h_score'].sum()) if m_cnt > 0 else 0
    pts = wins * 3 + draws

    xg_tot = float(xg_by_team.get(tid, 0.0)) if m_cnt > 0 else 0.0
    xga_tot = float(team_id_to_xga90.get(tid, 1.4)) * m_cnt if m_cnt > 0 else 0.0
    npxg_fpl = float(npxg_by_team.get(tid, 0.0)) if m_cnt > 0 else 0.0

    fpl_team_pen_missed = int(safe_num_col(elements_df[elements_df['team'] == tid], 'penalties_missed', 0).sum())
    if skrot in ppda_baza and ppda_baza[skrot].get('matches', 0) > 0:
        ppda_val = float(ppda_baza[skrot]['PPDA'])
        oppda_val = float(ppda_baza[skrot]['OPPDA'])
        pen_taken_cnt = max(int(ppda_baza[skrot].get('pen_taken', 0)), fpl_team_pen_missed)
        pen_conc_cnt = int(ppda_baza[skrot].get('pen_conceded', 0))
        pitch_npxg = float(ppda_baza[skrot].get('NPxG', 0.0) or 0.0)
        pitch_npxga = float(ppda_baza[skrot].get('NPxGA', 0.0) or 0.0)
        npxg_tot = pitch_npxg if pitch_npxg > 0 else (max(0.0, xg_tot - pen_taken_cnt * 0.78) if m_cnt > 0 else 0.0)
        npxga_tot = pitch_npxga if pitch_npxga > 0 else (max(0.0, xga_tot - pen_conc_cnt * 0.78) if m_cnt > 0 else 0.0)
        matched_ppda += 1
    else:
        ppda_val, oppda_val = 11.0, 11.0
        npxg_tot = npxg_fpl
        npxga_tot = xga_tot

    # npxg_tot / npxga_tot to wartości WYLICZONE (PitchAPI / karne) - zachowujemy je jako *_calc.
    npxg_calc, npxga_calc = npxg_tot, npxga_tot
    # Wartości używane w całym pliku: tryb bazowy, a nad nim ewentualne dane z Understat.
    if NPXG_SOURCE == "calc":
        npxg_tot, npxga_tot = npxg_calc, npxga_calc
    else:
        npxg_tot, npxga_tot = xg_tot, xga_tot
    if skrot in understat_ovr:
        us_np, us_npa = understat_ovr[skrot]
        if us_np is not None:
            npxg_tot = us_np
        if us_npa is not None:
            npxga_tot = us_npa

    clubs_rows.append({
        'team': tname, 'Skrót': skrot, 'matches': m_cnt,
        'wins': wins, 'draws': draws, 'loses': loses,
        'goals': goals, 'ga': ga, 'points': pts,
        'xG': xg_tot, 'NPxG': npxg_tot, 'xGA': xga_tot, 'NPxGA': npxga_tot,
        'NPxG_calc': npxg_calc, 'NPxGA_calc': npxga_calc,
        'PPDA': ppda_val, 'OPPDA': oppda_val, '_gd': goals - ga
    })

print(f"Dopasowano bazę PPDA/OPPDA dla {matched_ppda}/{len(clubs_rows)} klubów.")
print(f"NPxG/NPxGA: tryb '{NPXG_SOURCE}' ({'NPxG = xG, NPxGA = xGA' if NPXG_SOURCE == 'xg' else 'wartości wyliczone'}); "
      f"dane z Understat nadpisują {len(understat_ovr)}/{len(clubs_rows)} klubów.")

df_clubs = pd.DataFrame(clubs_rows).sort_values(
    by=['points', '_gd', 'goals'], ascending=[False, False, False]
).reset_index(drop=True)

club_max_mins = df_p.groupby('team')['min'].max().to_dict()
for idx_c, row_c in df_clubs.iterrows():
    t_nm = row_c['team']
    m_cur = int(row_c['matches'])
    m_from_mins = int(math.ceil(float(club_max_mins.get(t_nm, 0)) / 90.0))
    if m_from_mins > m_cur:
        df_clubs.at[idx_c, 'matches'] = m_from_mins

total_club_matches = float(df_clubs['matches'].sum())
DEFAULT_LEAGUE_XG90 = 1.42
DEFAULT_LEAGUE_XGC90 = 1.42

if total_club_matches > 0:
    mean_xgc90 = float(df_clubs['xGA'].sum() / total_club_matches)
    mean_npxgc90 = float(df_clubs['NPxGA'].sum() / total_club_matches)
    mean_xg90 = float(df_clubs['xG'].sum() / total_club_matches)
    m_denom = df_clubs['matches'].replace(0, 1).astype(float)
    med_npxgc90 = float(np.median(df_clubs['NPxGA'] / m_denom))
    med_xg90 = float(np.median(df_clubs['xG'] / m_denom))
else:
    mean_xgc90 = DEFAULT_LEAGUE_XGC90
    mean_npxgc90 = DEFAULT_LEAGUE_XGC90
    mean_xg90 = DEFAULT_LEAGUE_XG90
    med_npxgc90 = DEFAULT_LEAGUE_XGC90
    med_xg90 = DEFAULT_LEAGUE_XG90
    m_denom = pd.Series(1.0, index=df_clubs.index)

med_ppda = float(np.median(df_clubs['PPDA']))

def _calc_q_fdr_1_4(series, higher_is_harder=True):
    """Skala bazowa 1-4 wg rankingu klubów (20/30/30/20%). 1 = najłatwiejszy rywal, 4 = najtrudniejszy."""
    ranks = series.rank(ascending=higher_is_harder, method='average')
    n = max(len(series), 1)
    return [1 if r / n <= 0.20 else (2 if r / n <= 0.50 else (3 if r / n <= 0.80 else 4)) for r in ranks]

# ------------------------------------------------------------------------------
# FDR v2: siła klubów (korekta o terminarz + skurczenie), trudność w punktach FPL, skala 1-5
# ------------------------------------------------------------------------------
def _fdr_e_def(lam):
    """Oczekiwane punkty FPL obrońcy/bramkarza z czystego konta i straconych goli (Poisson): 4*P(0) - E[floor(GC/2)]."""
    p = math.exp(-lam); e = 4.0 * p; pk = p
    for k in range(1, 40):
        pk *= lam / k
        e -= (k // 2) * pk
    return e

def _fdr_cls_from_delta(d):
    t1, t2 = FDR_THRESHOLDS
    return 1 if d >= t2 else (2 if d >= t1 else (3 if d > -t1 else (4 if d > -t2 else 5)))

def _fdr_measure_cv(eta):
    """CV xG drużyny w pojedynczym meczu (po wyrównaniu o miejsce meczu), z danych kolejka po kolejce. None gdy za mało danych."""
    try:
        ff = finished_fix[finished_fix['event'].notna()]
        cnt, ha_map = {}, {}
        for r in ff.itertuples():
            for t, ha in ((int(r.team_h), 'H'), (int(r.team_a), 'A')):
                cnt[(t, int(r.event))] = cnt.get((t, int(r.event)), 0) + 1
                ha_map[(t, int(r.event))] = ha
        eid_team = dict(zip(df_p['id'], df_p['team_id']))
        xg_tg = {}
        for gw_k, d_k in gw_live_raw.items():
            for eid_k, st_k in d_k.items():
                t_k = eid_team.get(eid_k)
                if t_k is not None:
                    xg_tg[(int(t_k), int(gw_k))] = xg_tg.get((int(t_k), int(gw_k)), 0.0) + float(st_k.get('xg', 0.0))
        per_team = {}
        for (t_k, gw_k), v in xg_tg.items():
            if cnt.get((t_k, gw_k)) == 1:
                per_team.setdefault(t_k, []).append(v / (eta if ha_map[(t_k, gw_k)] == 'H' else 1.0 / eta))
        ss, dof, allv = 0.0, 0, []
        for t_k, vals in per_team.items():
            if len(vals) >= 4:
                arr = np.array(vals); ss += float(((arr - arr.mean()) ** 2).sum()); dof += len(arr) - 1; allv += vals
        if dof < 40 or not allv:
            return None
        cv_m = math.sqrt(ss / dof) / float(np.mean(allv))
        return float(min(max(cv_m, 0.40), 0.80))
    except Exception:
        return None

def _fdr_v2_build():
    shorts = [str(s) for s in df_clubs['Skrót']]
    idx = {s: i for i, s in enumerate(shorts)}
    N = len(shorts)
    n_arr = df_clubs['matches'].astype(float).values
    F0 = df_clubs['NPxG'].astype(float).values; A0 = df_clubs['NPxGA'].astype(float).values
    Gs = df_clubs['goals'].astype(float).values; GAs = df_clubs['ga'].astype(float).values
    ff = finished_fix[finished_fix['event'].notna()].copy()
    ti_l, oi_l, home_l = [], [], []
    for r in ff.itertuples():
        th, ta = id_to_short.get(int(r.team_h)), id_to_short.get(int(r.team_a))
        if th in idx and ta in idx:
            ti_l += [idx[th], idx[ta]]; oi_l += [idx[ta], idx[th]]; home_l += [1, 0]
    ti = np.array(ti_l, dtype=int); oi = np.array(oi_l, dtype=int); is_home = np.array(home_l, dtype=bool)
    n_matches = len(ti_l) // 2

    # --- czynnik gospodarza (na stronę)
    if FDR_ETA is not None:
        eta, eta_src = float(FDR_ETA), "ręcznie"
    else:
        H_g = float(ff['team_h_score'].sum()); A_g = float(ff['team_a_score'].sum())
        eta_hat = math.sqrt(H_g / A_g) if (H_g > 0 and A_g > 0) else 1.12
        eta = (n_matches * eta_hat + 200 * 1.12) / (n_matches + 200)      # skurczenie do 1.12 (200 "pseudo-meczów")
        eta_src = f"z wyników {eta_hat:.3f}, N={n_matches}"
    eta = min(max(eta, 1.0), 1.25)

    # --- szum: CV xG (zmierzone lub założone), gole ~ Poisson
    cv_meas = _fdr_measure_cv(eta) if FDR_CV_XG is None else None
    cv = float(FDR_CV_XG) if FDR_CV_XG is not None else (cv_meas if cv_meas is not None else 0.58)
    cv_src = "ręcznie" if FDR_CV_XG is not None else ("zmierzone" if cv_meas is not None else "założone")
    n_bar = max(float(n_arr.mean()), 1.0)
    lam_g = max(float(Gs.sum() / max(n_arr.sum(), 1.0)), 0.5)
    var_x = cv ** 2 / n_bar + FDR_TAU ** 2
    var_g = (1.0 / lam_g) / n_bar
    w_g = var_x / (var_x + var_g)                  # ważenie precyzją: waga goli
    var_comb = 1.0 / (1.0 / var_x + 1.0 / var_g)   # wariancja szumu połączonej oceny (skala względna)
    Fb = (1 - w_g) * F0 + w_g * Gs
    Ab = (1 - w_g) * A0 + w_g * GAs

    # --- siła ataku a_i i "dziurawość" obrony d_j (model mnożnikowy, iteracyjnie)
    a = np.ones(N); d = np.ones(N)
    mu = float(Fb.sum() / max(n_arr.sum(), 1.0))
    use_fit = (n_matches >= 10) and (n_bar >= FDR_MIN_MATCHES)
    if use_fit:
        Hf = np.where(is_home, eta, 1.0 / eta)
        for _ in range(200):
            den_a = np.bincount(ti, weights=mu * d[oi] * Hf, minlength=N)
            a = np.where(den_a > 0, Fb / np.where(den_a > 0, den_a, 1.0), 1.0)
            den_d = np.bincount(ti, weights=mu * a[oi] / Hf, minlength=N)
            d = np.where(den_d > 0, Ab / np.where(den_d > 0, den_d, 1.0), 1.0)
            a = a / a.mean(); d = d / d.mean()
            den_mu = float(np.bincount(ti, weights=a[ti] * d[oi] * Hf, minlength=N).sum())
            mu = float(Fb.sum() / den_mu) if den_mu > 0 else mu
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(d)) and np.isfinite(mu) and 0.3 <= mu <= 4.0):
            use_fit = False
    if not use_fit:
        # za mało meczów (lub brak zbieżności): proste ilorazy per mecz względem średniej ligi, bez korekty o terminarz
        mu = float(Fb.sum() / max(n_arr.sum(), 1.0))
        pm_f = np.where(n_arr > 0, Fb / np.maximum(n_arr, 1.0), mu); pm_a = np.where(n_arr > 0, Ab / np.maximum(n_arr, 1.0), mu)
        a = pm_f / max(float(pm_f.mean()), 1e-9); d = pm_a / max(float(pm_a.mean()), 1e-9)
    a = np.clip(a, 0.2, 5.0); d = np.clip(d, 0.2, 5.0)

    # --- skurczenie (empirical Bayes): rho = 1 - szum / zmienność obserwowana
    def _rho(r):
        obs = float(np.log(r).var(ddof=1)) if N > 1 else 0.0
        return float(min(1.0, max(FDR_RHO_MIN, 1.0 - var_comb / obs))) if obs > 0 else FDR_RHO_MIN
    rho_a, rho_d = (_rho(a), _rho(d)) if n_bar >= FDR_MIN_MATCHES else (FDR_RHO_MIN, FDR_RHO_MIN)
    a_s = np.exp(rho_a * np.log(a)); d_s = np.exp(rho_d * np.log(d))

    # --- K: bazowe punkty ofensywne regularnego MID/FWD na mecz
    if FDR_K_ATTACK is not None:
        K_att, k_src = float(FDR_K_ATTACK), "ręcznie"
    else:
        reg = df_p[(df_p['Pozycja'].isin(['MID', 'FWD'])) & (df_p['min'] >= 0.55 * 90.0 * float(n_arr.max()))].copy()
        if len(reg) >= 30:
            reg['atk_pts'] = reg['xG90'] * np.where(reg['Pozycja'] == 'MID', 5.0, 4.0) + reg['xA90'] * 3.0
            K_att = 0.5 * (float(np.average(reg['atk_pts'], weights=reg['min'])) + float(reg.sort_values('atk_pts', ascending=False).head(60)['atk_pts'].mean()))
            k_src = f"z danych, N={len(reg)}"
        else:
            K_att, k_src = 1.6, "domyślne"

    # --- trudność w punktach FPL: tabela (rywal, miejsce MOJEJ drużyny) i wersja neutralna
    base_def = _fdr_e_def(mu)
    tbl, neutral, g_def = {}, {}, {}
    for j, s in enumerate(shorts):
        for ha in ('H', 'A', 'N'):
            Hm = eta if ha == 'H' else (1.0 / eta if ha == 'A' else 1.0)
            d_atk = K_att * (d_s[j] * Hm - 1.0)                     # + = łatwiej o punkty w ataku
            lam = mu * a_s[j] / Hm
            d_def = _fdr_e_def(lam) - base_def                       # + = łatwiej o czyste konto
            row = {'atk': _fdr_cls_from_delta(d_atk), 'def': _fdr_cls_from_delta(d_def),
                   'ovr': _fdr_cls_from_delta(0.5 * (d_atk + d_def)),
                   'd_atk': d_atk, 'd_def': d_def, 'cs': math.exp(-lam)}
            if ha == 'N':
                neutral[s] = row
            else:
                tbl[(s, ha)] = row
        g_def[s] = mu * d_s[j]
    diag = {'eta': eta, 'eta_src': eta_src, 'cv': cv, 'cv_src': cv_src, 'w_g': w_g, 'rho_a': rho_a, 'rho_d': rho_d,
            'K': K_att, 'k_src': k_src, 'mu': mu, 'n_matches': n_matches, 'sd_noise': math.sqrt(var_comb),
            'fit': 'z korektą o terminarz' if use_fit else 'proste ilorazy (za mało meczów)'}
    return {'tbl': tbl, 'neutral': neutral, 'g_def': g_def, 'diag': diag}

fdr_v2 = None
if FDR_MODEL == "v2":
    try:
        fdr_v2 = _fdr_v2_build()
    except Exception:
        import traceback
        traceback.print_exc()
        print("!!! FDR v2: BŁĄD obliczeń (szczegóły powyżej). Przechodzę awaryjnie na tryb 'legacy', żeby strona się wygenerowała.")
        FDR_MODEL = "legacy"

if FDR_MODEL == "v2":
    df_clubs['Taktyczne xGC90'] = df_clubs['Skrót'].map(fdr_v2['g_def']).astype(float)   # oczekiwane gole stracone vs przeciętny atak (neutralnie, po korekcie)
    df_clubs['xGD'] = (df_clubs['NPxG'] - df_clubs['NPxGA']) / m_denom
    df_clubs['FDR'] = df_clubs['Skrót'].map(lambda s_: fdr_v2['neutral'][str(s_)]['ovr']).astype(int)
    df_clubs['FDR_Atak'] = df_clubs['Skrót'].map(lambda s_: fdr_v2['neutral'][str(s_)]['atk']).astype(int)
    df_clubs['FDR_Obrona'] = df_clubs['Skrót'].map(lambda s_: fdr_v2['neutral'][str(s_)]['def']).astype(int)
    _dg = fdr_v2['diag']
    print(f"FDR v2: eta={_dg['eta']:.3f} ({_dg['eta_src']}) | CV_xG={_dg['cv']:.2f} ({_dg['cv_src']}) | waga goli={_dg['w_g']:.2f} | "
          f"rho atak/obrona={_dg['rho_a']:.2f}/{_dg['rho_d']:.2f} | K={_dg['K']:.2f} pkt ({_dg['k_src']}) | mu={_dg['mu']:.3f} | {_dg['fit']}")
    print("   klasy (rywal neutralnie): ATK", dict(sorted(df_clubs['FDR_Atak'].value_counts().items())),
          "| DEF", dict(sorted(df_clubs['FDR_Obrona'].value_counts().items())))
else:
    _w_fdr = min(max(float(FDR_GOALS_WEIGHT), 0.0), 1.0)
    _m_fdr = df_clubs['matches'].clip(lower=1).astype(float)
    # Siła obrony rywala (do FDR Atak) i siła ataku rywala (do FDR Obrona): xG-owa wartość + częściowa regresja do goli
    df_clubs['_fdr_def_str'] = (1 - _w_fdr) * (df_clubs['NPxGA'] / _m_fdr) + _w_fdr * (df_clubs['ga'] / _m_fdr)
    df_clubs['_fdr_att_str'] = (1 - _w_fdr) * (df_clubs['NPxG'] / _m_fdr) + _w_fdr * (df_clubs['goals'] / _m_fdr)

    def calc_takt_xgc90(r):
        base = r['_fdr_def_str']
        if not FDR_USE_PPDA_MOD:
            return base
        m_s = max(float(r['matches']), 1.0)
        xgc_m = r['NPxGA'] / m_s
        ppda = r['PPDA']
        if ppda < 11 and xgc_m < 1.2: mod = 0.85
        elif ppda < 11 and xgc_m >= 1.2: mod = 1.2
        elif ppda > 14 and xgc_m < 1.2: mod = 0.9
        elif ppda > 14 and xgc_m >= 1.2: mod = 1.05
        else: mod = 1.0
        return base * mod

    df_clubs['Taktyczne xGC90'] = df_clubs.apply(calc_takt_xgc90, axis=1)
    df_clubs['xGD'] = (df_clubs['NPxG'] - df_clubs['NPxGA']) / m_denom

    # FDR Ogólny: ranking siły netto (atak - obrona), ta sama skala 1-4 co Atak/Obrona (dawne progi dawały max 4, "5" było nieosiągalne)
    df_clubs['FDR'] = _calc_q_fdr_1_4(df_clubs['_fdr_att_str'] - df_clubs['_fdr_def_str'], higher_is_harder=True)
    df_clubs['FDR_Atak'] = _calc_q_fdr_1_4(df_clubs['Taktyczne xGC90'], higher_is_harder=False)
    df_clubs['FDR_Obrona'] = _calc_q_fdr_1_4(df_clubs['_fdr_att_str'], higher_is_harder=True)

short_to_overall = dict(zip(df_clubs['Skrót'], df_clubs['FDR']))
short_to_atk = dict(zip(df_clubs['Skrót'], df_clubs['FDR_Atak']))
short_to_def = dict(zip(df_clubs['Skrót'], df_clubs['FDR_Obrona']))

def _fdr_cls(kind, opp, ha):
    """Klasa FDR (1-5) meczu z rywalem `opp`, gdy moja drużyna gra u siebie (ha='H') lub na wyjeździe (ha='A').
    kind: 'ovr' (ogólny), 'atk' (MID/FWD), 'def' (DEF/GKP)."""
    if FDR_MODEL == "v2":
        row = fdr_v2['tbl'].get((str(opp), ha))
        return int(row[kind]) if row else 3
    base = {'ovr': short_to_overall, 'atk': short_to_atk, 'def': short_to_def}[kind]
    return min(5, int(base.get(opp, 3)) + (1 if ha == 'A' else 0))
short_to_xga = dict(zip(df_clubs['Skrót'], df_clubs['xGA']))
short_to_npxga = dict(zip(df_clubs['Skrót'], df_clubs['NPxGA']))
short_to_xg = dict(zip(df_clubs['Skrót'], df_clubs['xG']))
short_to_matches = dict(zip(df_clubs['Skrót'], df_clubs['matches']))
short_to_ppda = dict(zip(df_clubs['Skrót'], df_clubs['PPDA']))
team_to_xga = dict(zip(df_clubs['team'], df_clubs['xGA']))
team_to_npxg = dict(zip(df_clubs['team'], df_clubs['NPxG']))
team_to_matches = dict(zip(df_clubs['team'], df_clubs['matches']))
team_to_overall = dict(zip(df_clubs['team'], df_clubs['FDR']))
team_to_atk = dict(zip(df_clubs['team'], df_clubs['FDR_Atak']))
team_to_def = dict(zip(df_clubs['team'], df_clubs['FDR_Obrona']))
max_matches = max(float(df_clubs['matches'].max()), 1.0)
l5_denom = max(float(len(l5_gws)), 1.0)

# ==============================================================================
# 3. MACIERZ FDR & TABELA CHIPÓW
# ==============================================================================
gw_meta = []
for _, ev in events_df.sort_values('id').iterrows():
    gw_i = int(ev['id'])
    if gw_i < 1 or gw_i > 38:
        continue
    dl = str(ev.get('deadline_time', '') or '')
    dt_iso = dl[:10] if len(dl) >= 10 else ''
    dt_short = f"{dt_iso[8:10]}.{dt_iso[5:7]}" if len(dt_iso) == 10 else ''
    gw_meta.append({'gw': gw_i, 'label': f"GW{gw_i}", 'date': dt_iso, 'short_date': dt_short})

rolling_gws = [next_gw_num + i for i in range(6) if next_gw_num + i <= 38]
planer_gws = [next_gw_num + i for i in range(12) if next_gw_num + i <= 38]

sched_fix = fixtures_df[fixtures_df['event'].notna()].copy()
sched_fix['event'] = sched_fix['event'].astype(int)

fdr_matrix = []
team_fixtures = {}
team_fixtures_short = {}
chip_matrix = []
chip_scores_by_gw = {gw: [] for gw in range(1, 39)}

for _, t_row in teams_df.sort_values('name').iterrows():
    tid = int(t_row['id'])
    tname = str(t_row['name']).strip()
    tshort = str(t_row['short_name']).strip()

    row_fdr = {
        'Klub': tname,
        'FDR_Overall': int(team_to_overall.get(tname, 3)),
        'FDR_Atak': int(team_to_atk.get(tname, 3)),
        'FDR_Obrona': int(team_to_def.get(tname, 3)),
        'fixtures': []
    }
    row_chip = {'Klub': tname, 'scores': []}
    team_fixtures[tname] = {}
    team_fixtures_short[tshort] = {}

    t_m_cnt = float(team_to_matches.get(tname, 0.0))
    t_npxg_90 = (team_to_npxg.get(tname, 0.0) / t_m_cnt) if t_m_cnt > 0 else 0.0

    for gw_i in range(1, 39):
        m = sched_fix[(sched_fix['event'] == gw_i) & ((sched_fix['team_h'] == tid) | (sched_fix['team_a'] == tid))]
        if m.empty:
            cell_obj = {'text': 'BLANK', 'opp': '', 'ha': '', 'fdr_overall': 0, 'fdr_atk': 0, 'fdr_def': 0, 'matches': []}
            c_score = 0.0
        else:
            parts, ov_l, atk_l, def_l, m_details = [], [], [], [], []
            c_score = 0.0
            for _, mr in m.iterrows():
                if int(mr['team_h']) == tid:
                    opp = id_to_short[int(mr['team_a'])]
                    ha = "H"
                else:
                    opp = id_to_short[int(mr['team_h'])]
                    ha = "A"
                f_ov = _fdr_cls('ovr', opp, ha)
                f_atk = _fdr_cls('atk', opp, ha)
                f_def = _fdr_cls('def', opp, ha)
                parts.append(f"{opp}-{ha}")
                ov_l.append(f_ov); atk_l.append(f_atk); def_l.append(f_def)
                m_details.append((opp, ha))

                opp_m_cnt = float(short_to_matches.get(opp, 0.0))
                opp_npxga_90 = (short_to_npxga.get(opp, 0.0) / opp_m_cnt) if opp_m_cnt > 0 else 0.0
                c_score += t_npxg_90 * opp_npxga_90 * (1.10 if ha == "H" else 0.90) / 1.5

            cell_obj = {
                'text': " + ".join(parts),
                'opp': m_details[0][0],
                'ha': m_details[0][1],
                'fdr_overall': int(round(np.mean(ov_l))),
                'fdr_atk': int(round(np.mean(atk_l))),
                'fdr_def': int(round(np.mean(def_l))),
                'matches': m_details
            }

        slim = {k: cell_obj[k] for k in ['text', 'opp', 'ha', 'fdr_overall', 'fdr_atk', 'fdr_def']}
        row_fdr['fixtures'].append(slim)
        team_fixtures[tname][gw_i] = cell_obj
        team_fixtures_short[tshort][str(gw_i)] = slim
        row_chip['scores'].append(round(c_score, 2))
        chip_scores_by_gw[gw_i].append((tname, cell_obj['text'], c_score))

    fdr_matrix.append(row_fdr)
    chip_matrix.append(row_chip)
# ==============================================================================
# 4. SILNIK EXPECTED POINTS (xPts — 9 SKŁADNIKÓW) + KOKPIT + PLANER 12GW
# ==============================================================================
print("4/5 Przeliczanie silnika xPts (9 składników), Kokpitu i Skanera...")

def nb_tail(k_min, mu, disp=1.7):
    if mu <= 0.0:
        return 0.0
    if k_min <= 0:
        return 1.0
    if disp <= 1.001:
        cdf = 0.0
        term = math.exp(-mu)
        for k in range(k_min):
            if k > 0:
                term *= mu / k
            cdf += term
        return max(0.0, min(1.0, 1.0 - cdf))
    r = mu / (disp - 1.0)
    p = 1.0 / disp
    q = 1.0 - p
    term = p ** r
    cdf = 0.0
    for k in range(k_min):
        if k > 0:
            term *= ((r + k - 1.0) / k) * q
        cdf += term
    return max(0.0, min(1.0, 1.0 - cdf))

def expected_gc_moments(lam):
    if lam <= 0.0:
        return 0.0, 0.0
    e1, e2 = 0.0, 0.0
    term = math.exp(-lam)
    for k in range(1, 16):
        term *= lam / k
        if k >= 2:
            pen = k // 2
            e1 += pen * term
            e2 += (pen * pen) * term
    return e1, e2

def expected_saves_moments(lam):
    if lam <= 0.0:
        return 0.0, 0.0
    e1, e2 = 0.0, 0.0
    term = math.exp(-lam)
    for k in range(1, 24):
        term *= lam / k
        if k >= 3:
            pts = k // 3
            e1 += pts * term
            e2 += (pts * pts) * term
    return e1, e2

def mins_to_probs(xm):
    if xm <= 0.1:
        return 0.0, 0.0
    p_play = min(0.99, 1.0 - math.exp(-xm / 10.0))
    sig_raw = 1.0 / (1.0 + math.exp(-(xm - 57.5) / 7.5))
    sig_zero = 1.0 / (1.0 + math.exp(57.5 / 7.5))
    p_60_base = max(0.0, (sig_raw - sig_zero) / (1.0 - sig_zero))
    p_60 = min(p_play * 0.995, p_60_base)
    return p_play, p_60

# Średnie pozycyjne (priory do stabilizacji graczy z małą próbką minut)
default_priors = {
    'GKP': {'xg': 0.00, 'xa': 0.01, 'dc': 0.0, 'sv': 3.0, 'bon': 0.30, 'yc': 0.05, 'rc': 0.005},
    'DEF': {'xg': 0.06, 'xa': 0.07, 'dc': 7.5, 'sv': 0.0, 'bon': 0.25, 'yc': 0.18, 'rc': 0.010},
    'MID': {'xg': 0.22, 'xa': 0.16, 'dc': 6.5, 'sv': 0.0, 'bon': 0.28, 'yc': 0.18, 'rc': 0.008},
    'FWD': {'xg': 0.42, 'xa': 0.12, 'dc': 3.5, 'sv': 0.0, 'bon': 0.35, 'yc': 0.12, 'rc': 0.008},
}
pos_priors = {}
for pz in ['GKP', 'DEF', 'MID', 'FWD']:
    sub = df_p[(df_p['Pozycja'] == pz) & (df_p['min'] > 0)]
    if len(sub) >= 5 and sub['min'].sum() >= 90:
        m90 = sub['min'].sum() / 90.0
        pos_priors[pz] = {
            'xg': float(sub['NPxG'].sum() / m90),
            'xa': float(sub['xA'].sum() / m90),
            'dc': float(sub['DefCon'].sum() / m90),
            'sv': float(sub['Obrony'].sum() / m90),
            'bon': float(sub['Bonus'].sum() / m90),
            'yc': float(sub['ZK'].sum() / m90),
            'rc': float(sub['CzK'].sum() / m90),
        }
    else:
        pos_priors[pz] = default_priors[pz]

# ==============================================================================
# PARAMETRY KONFIGURACYJNE SILNIKA (DO STROJENIA W TRAKCIE SEZONU)
# ==============================================================================
PRIOR_ATK = 900.0          # Siła wygładzania (minuty) dla NPxG/90 i xA/90
PRIOR_DC = 450.0           # Siła wygładzania (minuty) dla DefCon/90 i Obrony/90
PRIOR_BON = 630.0          # Siła wygładzania (minuty) dla Bonus/90
PRIOR_CRD = 630.0          # Siła wygładzania (minuty) dla kartek
EWMA_HALF_LIFE = 6.0       # Okres połowicznego zaniku formy (w meczach)
DEFCON_DISP = 1.7          # Nadmierna dyspersja NB dla DefCon (Var = disp * mu)
GW_DECAY = 0.88            # Dyskonto czasowe na kolejkę w przód
FT_VALUE = 1.75            # Wycena 1 darmowego transferu (system do 5 FT)
HIT_COST = 4.0             # Koszt płatnego transferu (-4.0 pkt)
PEN_RATE_PER_MATCH = 0.14  # Średnia liczba karnych na mecz dla 1. wykonawcy
PEN_CONV_PROB = 0.78       # Skuteczność rzutu karnego (i wartość xG)
HA_ATK_MULT = 1.10         # Mnożnik ataku u siebie (wyjazd = 2 - HA_ATK_MULT = 0.90)
HA_DEF_MULT = 0.90         # Mnożnik traconych goli u siebie (wyjazd = 2 - HA_DEF_MULT = 1.10)

GOAL_PTS = {'GKP': 10.0, 'DEF': 6.0, 'MID': 5.0, 'FWD': 4.0}

scenariusz_map = {
    "MM": ("🚧 Elitarny Pressing (Ciężko o punkty, mało miejsca)", 0.85, 0.90),
    "MD": ("🎁 Samobójczy Pressing (Dziurawi. Autostrada na kontry!)", 1.25, 1.15),
    "DM": ("🧱 Elitarny Autobus (Szczelni. Bicie głową w mur)", 0.80, 0.88),
    "DD": ("🎪 Chłopcy do bicia (Słaby blok. Trening strzelecki)", 1.20, 1.12),
}

def _eval_single_mins_state(poz, m_state, npxg90_eff, xa90_eff, defcon90_eff, saves90_eff,
                            bonus90_eff, yc90_eff, rc90_eff, is_pen,
                            atk_mult, pen_mult, lam_gc_match, def_work_mult, save_mult):
    if m_state <= 0.1:
        return [0.0] * 9, 0.0, 0.0, 0.0, 0.0
    _, p_60_s = mins_to_probs(m_state)
    p_play_s = 1.0  # Warunkowo na wejście na boisko w stanie START lub SUB
    mf_s = m_state / 90.0
    w_g = GOAL_PTS.get(poz, 4.0)
    cs_val = 4.0 if poz in ('GKP', 'DEF') else (1.0 if poz == 'MID' else 0.0)

    # 1. Występ
    pts_app_s = p_play_s + p_60_s

    # 2. Gole (gra otwarta NPxG + rzuty karne dla 1. wykonawcy wraz z ryzykiem pudła -2 pkt)
    exp_npg_s = npxg90_eff * mf_s * atk_mult
    pen_att_s = (PEN_RATE_PER_MATCH * pen_mult * mf_s) if is_pen else 0.0
    exp_pen_g_s = pen_att_s * PEN_CONV_PROB
    exp_g_s = exp_npg_s + exp_pen_g_s
    pts_g_s = exp_g_s * w_g - 2.0 * pen_att_s * (1.0 - PEN_CONV_PROB)

    # 3. Asysty
    exp_a_s = xa90_eff * mf_s * atk_mult
    pts_a_s = exp_a_s * 3.0

    # 4. Czyste konto (czas ekspozycji ograniczony do minut na boisku) i 5. Kara za stracone gole
    cs_time_frac = max(60.0, min(90.0, m_state)) / 90.0
    cs_prob_s = math.exp(-lam_gc_match * cs_time_frac)
    pts_cs_s = cs_prob_s * p_60_s * cs_val
    gc_e1_s, gc_e2_s = expected_gc_moments(lam_gc_match * mf_s) if poz in ('GKP', 'DEF') else (0.0, 0.0)
    pts_gc_s = -gc_e1_s

    # 6. DefCon (Rozkład Ujemny Dwumianowy z nadmierną dyspersją DEFCON_DISP)
    if poz in ('DEF', 'MID', 'FWD'):
        lam_dc_s = defcon90_eff * mf_s * def_work_mult
        p_dc_s = nb_tail(10 if poz == 'DEF' else 12, lam_dc_s, disp=DEFCON_DISP)
        pts_dc_s = p_dc_s * 2.0
    else:
        p_dc_s, pts_dc_s = 0.0, 0.0

    # 7. Obrony bramkarza
    if poz == 'GKP':
        sv_e1_s, sv_e2_s = expected_saves_moments(saves90_eff * mf_s * save_mult)
        pts_sv_s = sv_e1_s
    else:
        sv_e1_s, sv_e2_s, pts_sv_s = 0.0, 0.0, 0.0

    # 8. Bonus (rekalibracja BPS 2026/27: niższa waga DefCon, wyższa kreacji/obron, mniejszy udział historii)
    match_bon_s = (
        exp_g_s * 0.85 + exp_a_s * 0.60 +
        (cs_prob_s * p_60_s * 0.45 if poz in ('GKP', 'DEF') else 0.0) +
        pts_sv_s * 0.35 + pts_dc_s * 0.05
    )
    pts_bon_s = min(2.2, 0.75 * match_bon_s + 0.25 * (bonus90_eff * mf_s))
    pts_crd_s = -(yc90_eff * 1.0 + rc90_eff * 3.0) * mf_s

    brk_s = [pts_app_s, pts_g_s, pts_a_s, pts_cs_s, pts_gc_s, pts_dc_s, pts_sv_s, pts_bon_s, pts_crd_s]

    # Wariancja warunkowa w danym stanie minutowym
    var_app = max(0.0, p_60_s * (1.0 - p_60_s))
    var_g = ((w_g + 0.75) ** 2) * exp_g_s + (4.0 * pen_att_s * (1.0 - PEN_CONV_PROB))
    var_a = ((3.0 + 0.45) ** 2) * exp_a_s
    p_cs_eff = cs_prob_s * p_60_s
    cs_pay = cs_val + (0.34 if poz in ('GKP', 'DEF') else 0.0)
    var_cs = (cs_pay ** 2) * p_cs_eff * (1.0 - p_cs_eff)
    var_gc = max(0.0, gc_e2_s - gc_e1_s * gc_e1_s)
    var_def_shared = var_cs + var_gc + 2.0 * (cs_pay * p_cs_eff) * gc_e1_s
    mu_def_s = (cs_pay * p_cs_eff - gc_e1_s) if poz in ('GKP', 'DEF', 'MID') else 0.0
    var_dc = 4.0 * p_dc_s * (1.0 - p_dc_s)
    var_sv = max(0.0, sv_e2_s - sv_e1_s * sv_e1_s)
    var_bon_resid = max(0.0, 0.55 * pts_bon_s * (2.2 - pts_bon_s))
    var_crd = (yc90_eff * 1.0 + rc90_eff * 9.0) * mf_s
    var_s = var_app + var_g + var_a + var_def_shared + var_dc + var_sv + var_bon_resid + var_crd

    return brk_s, var_s, mu_def_s, var_def_shared, exp_g_s

def calc_match_xpts(poz, p_start, m_start, p_sub, m_sub, avail, npxg90_eff, xa90_eff, defcon90_eff,
                    saves90_eff, bonus90_eff, yc90_eff, rc90_eff, xgc90_team, opp, ha, is_pen=0):
    w_start = avail * max(0.0, min(1.0, p_start))
    w_sub = avail * max(0.0, min(1.0 - p_start, p_sub))
    if (w_start + w_sub) <= 0.001 or not opp:
        return [0.0] * 9, 0.0, 0.0, 0.0, 0.0, 0.0

    opp_m = float(short_to_matches.get(opp, 0))
    opp_npxga90 = (short_to_npxga.get(opp, 0.0) / opp_m) if opp_m > 0 else mean_npxgc90
    opp_xg90 = (short_to_xg.get(opp, 0.0) / opp_m) if opp_m > 0 else mean_xg90

    ha_atk = HA_ATK_MULT if ha == "H" else (2.0 - HA_ATK_MULT)
    ha_def = HA_DEF_MULT if ha == "H" else (2.0 - HA_DEF_MULT)

    opp_npxga_ha = opp_npxga90 * ha_atk
    atk_mult = max(0.45, min(1.80, opp_npxga_ha / max(mean_npxgc90, 0.5)))
    pen_mult = max(0.75, min(1.35, atk_mult ** 0.5))

    lam_gc_match = max(0.32, ((xgc90_team * opp_xg90) / max(mean_xg90, 0.5)) * ha_def)
    cs_prob_team = math.exp(-lam_gc_match)

    def_work_mult = max(0.85, min(1.15, ((opp_xg90 / max(mean_xg90, 0.5)) ** 0.5) * (0.95 if ha == "H" else 1.05)))
    save_mult = max(0.75, min(1.35, (opp_xg90 / max(mean_xg90, 0.5)) * (0.92 if ha == "H" else 1.08)))

    brk_st, var_st, mu_def_st, v_def_st, eg_st = _eval_single_mins_state(
        poz, m_start, npxg90_eff, xa90_eff, defcon90_eff, saves90_eff,
        bonus90_eff, yc90_eff, rc90_eff, is_pen,
        atk_mult, pen_mult, lam_gc_match, def_work_mult, save_mult
    )
    brk_sb, var_sb, mu_def_sb, v_def_sb, eg_sb = _eval_single_mins_state(
        poz, m_sub, npxg90_eff, xa90_eff, defcon90_eff, saves90_eff,
        bonus90_eff, yc90_eff, rc90_eff, is_pen,
        atk_mult, pen_mult, lam_gc_match, def_work_mult, save_mult
    )

    brk = [w_start * brk_st[i] + w_sub * brk_sb[i] for i in range(9)]
    mu_st = sum(brk_st)
    mu_sb = sum(brk_sb)
    mu_tot = sum(brk)
    w_dnp = max(0.0, 1.0 - w_start - w_sub)

    # Prawo Całkowitej Wariancji dla rozłącznych stanów (START / SUB / DNP)
    var_tot = (
        w_start * var_st + w_sub * var_sb
        + w_start * ((mu_st - mu_tot) ** 2)
        + w_sub * ((mu_sb - mu_tot) ** 2)
        + w_dnp * ((0.0 - mu_tot) ** 2)
    )
    mu_def_tot = w_start * mu_def_st + w_sub * mu_def_sb
    var_def_tot = (
        w_start * v_def_st + w_sub * v_def_sb
        + w_start * ((mu_def_st - mu_def_tot) ** 2)
        + w_sub * ((mu_def_sb - mu_def_tot) ** 2)
        + w_dnp * ((0.0 - mu_def_tot) ** 2)
    )
    cs_sd = math.sqrt(max(0.0, var_def_tot)) if poz in ('GKP', 'DEF', 'MID') else 0.0
    exp_g_tot = w_start * eg_st + w_sub * eg_sb

    return brk, cs_prob_team, opp_npxga_ha, var_tot, cs_sd, exp_g_tot

def get_scenario_for_opp(opp):
    if not opp:
        return "", "Brak danych", 1.0, 1.0
    ppda_o = short_to_ppda.get(opp, 0.0)
    opp_m_sc = float(short_to_matches.get(opp, 0.0))
    xga90_o = (short_to_xga.get(opp, 0.0) / opp_m_sc) if opp_m_sc > 0 else mean_xgc90
    szyfr = ("D" if ppda_o > med_ppda else "M") + ("D" if xga90_o > med_npxgc90 else "M")
    desc, old_b, xpts_b = scenariusz_map.get(szyfr, ("Brak danych", 1.0, 1.0))
    return szyfr, desc, old_b, xpts_b

gw_date_map = {g['gw']: g['date'] for g in gw_meta}

def parse_return_date(news_str, ref_date_iso):
    if not news_str:
        return None
    low = news_str.lower()
    if "unknown return date" in low:
        return "UNKNOWN"
    m = re.search(r'(?:expected back|until)\s+(\d{1,2})\s+([a-z]{3,9})\.?', low)
    if not m:
        return None
    mon_map = {
        'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
        'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12
    }
    mon = mon_map.get(m.group(2)[:3])
    if not mon:
        return None
    try:
        ref_dt = datetime.strptime(ref_date_iso[:10], "%Y-%m-%d")
        yr = ref_dt.year
        if ref_dt.month >= 8 and mon <= 6:
            yr += 1
        elif ref_dt.month <= 6 and mon >= 8:
            yr -= 1
        return datetime(yr, mon, int(m.group(1))).strftime("%Y-%m-%d")
    except Exception:
        return None

def calc_gw_avail(status_p, chance_p, ret_date, gw_num):
    if status_p == 'u':
        return 0.0
    if gw_num == next_gw_num:
        return chance_p / 100.0
    gw_dt = gw_date_map.get(gw_num, '')
    if status_p == 's':
        if ret_date == "UNKNOWN":
            return 0.0
        if ret_date and gw_dt and gw_dt < ret_date:
            return 0.0
        return 1.0
    if status_p in ('i', 'n') and chance_p == 0:
        if ret_date == "UNKNOWN":
            return 0.0
        if ret_date and gw_dt and gw_dt < ret_date:
            return 0.0
    return 1.0

def preseason_bimodal_mins(poz, cena):
    if poz == 'GKP':
        return (0.86, 90.0, 0.01, 15.0) if cena >= 4.5 else (0.05, 85.0, 0.02, 15.0)
    if poz == 'DEF':
        if cena >= 5.0: return (0.85, 85.0, 0.05, 18.0)
        if cena >= 4.5: return (0.74, 82.0, 0.09, 18.0)
        return (0.20, 75.0, 0.12, 18.0)
    if poz == 'MID':
        if cena >= 7.0: return (0.86, 83.0, 0.07, 20.0)
        if cena >= 5.5: return (0.74, 78.0, 0.13, 21.0)
        return (0.25, 70.0, 0.18, 19.0)
    if cena >= 7.5: return (0.85, 83.0, 0.08, 20.0)
    if cena >= 6.0: return (0.72, 77.0, 0.15, 21.0)
    return (0.22, 68.0, 0.20, 19.0)

kokpit_rows = []
planer_xpts_map = {}
buk_rows = []
ewma_lam = math.log(2.0) / max(EWMA_HALF_LIFE, 1.0)

for _, p in df_p.iterrows():
    eid = int(p['id'])
    zaw = p['player']
    klub = p['team']
    poz = p['Pozycja']
    if poz not in pos_priors:
        continue

    minuty = float(p['min'])
    min_l5 = float(p['min_l5'])
    played_l5 = int(p['played_l5'])
    starts_l5 = int(p['starts_l5'])
    subs_l5 = int(p['subs_l5'])
    last_min = int(p['last_min'])
    apps_p = int(p['apps'])
    zk_p = int(p['ZK'])
    is_pen_p = int(p['is_pen'])
    cena_p = float(p['Cena'])

    club_m = float(team_to_matches.get(klub, 0))
    club_l5_m = float(p['club_l5_m'])
    sr_min = min(90.0, minuty / club_m) if club_m > 0 else 0.0
    sr_min_l5 = min(90.0, min_l5 / club_l5_m) if club_l5_m > 0 else sr_min

    status_p = str(p['status'])
    chance_p = int(p['chance'])
    news_p = str(p['news'])
    ret_date = parse_return_date(news_p, updated_at[:10])

    hist_entries = player_gw_hist.get(eid, [])
    starts_mins_all = [min(90, h['min']) for _, h in hist_entries if h['min'] >= 46]
    subs_mins_all = [h['min'] for _, h in hist_entries if 0 < h['min'] < 46]

    # Dwumodalny rozkład minut (p_start, m_start, p_sub, m_sub)
    if status_p == 'u':
        p_start, m_start, p_sub, m_sub = 0.0, 0.0, 0.0, 0.0
    elif total_club_matches == 0 or club_m <= 0:
        if chance_p == 0:
            p_start, m_start, p_sub, m_sub = 0.0, 0.0, 0.0, 0.0
        else:
            p_start, m_start, p_sub, m_sub = preseason_bimodal_mins(poz, cena_p)
    else:
        n_st_all = len(starts_mins_all) if hist_entries else apps_p
        n_played_all = len(starts_mins_all) + len(subs_mins_all) if hist_entries else apps_p
        if starts_mins_all:
            m_start = min(90.0, max(55.0, (sum(starts_mins_all) + 2.0 * 80.0) / (len(starts_mins_all) + 2.0)))
        elif apps_p > 0:
            m_start = min(90.0, max(58.0, minuty / float(apps_p)))
        else:
            m_start = 78.0

        m_sub = min(38.0, max(10.0, (sum(subs_mins_all) + 2.0 * 20.0) / (len(subs_mins_all) + 2.0))) if subs_mins_all else 20.0

        r_start_sez = min(1.0, n_st_all / club_m)
        non_st_sez = max(1.0, club_m - n_st_all)
        r_sub_sez = min(0.85, len(subs_mins_all) / non_st_sez) if hist_entries else min(0.50, max(0, int(round(minuty / 22.0)) - apps_p) / non_st_sez)

        if club_l5_m > 0:
            r_start_l5 = min(1.0, starts_l5 / club_l5_m)
            non_st_l5 = max(1.0, club_l5_m - starts_l5)
            r_sub_l5 = min(0.85, subs_l5 / non_st_l5)
        else:
            r_start_l5, r_sub_l5 = r_start_sez, r_sub_sez

        r_start_healthy = min(0.95, n_st_all / float(n_played_all)) if n_played_all > 0 else 0.0
        is_returning_nailed = (
            played_l5 == 0 and n_st_all >= 3 and n_played_all > 0 and
            (status_p != 'a' or (n_st_all >= 6 and r_start_healthy >= 0.80))
        )
        if chance_p >= 75 and last_min >= 60 and starts_l5 > 0:
            r_start_active = min(1.0, starts_l5 / max(1.0, float(played_l5)))
            p_start = 0.35 * r_start_sez + 0.65 * r_start_active
        elif is_returning_nailed:
            # Ochrona starterów wracających po dłuższej pauzie (również po zdjęciu flagi na 'a')
            p_start = 0.50 * r_start_healthy + 0.50 * r_start_sez
        elif chance_p == 100 and last_min == 0 and starts_l5 >= 2 and r_start_sez >= 0.70:
            p_start = 0.65 * r_start_sez + 0.35 * r_start_l5
        else:
            p_start = 0.35 * r_start_sez + 0.65 * r_start_l5

        if club_m < 3:
            w_prior_m = (3.0 - club_m) / 3.0
            p_st_pr, _, p_sb_pr, _ = preseason_bimodal_mins(poz, cena_p)
            p_start = (1.0 - w_prior_m) * p_start + w_prior_m * p_st_pr

        p_start = max(0.0, min(0.98, p_start))
        p_sub_cond = 0.40 * r_sub_sez + 0.60 * r_sub_l5
        p_sub = max(0.0, min(1.0 - p_start, (1.0 - p_start) * p_sub_cond))

    x_mins_base = p_start * m_start + p_sub * m_sub

    # Wygładzanie bayesowskie + ciągłe ważenie czasowe EWMA (half-life = EWMA_HALF_LIFE)
    pr = pos_priors[poz]
    xg_l5 = float(p['xg_l5'])
    xa_l5 = float(p['xa_l5'])
    played_hist = [(gw_id, h) for gw_id, h in hist_entries if h['min'] > 0]
    if played_hist and minuty > 0:
        tid_p = int(p['team_id'])
        ref_gw_ewma = curr_gw_id if (curr_gw_id and tid_p in teams_played_curr_gw) else (finished_gw_ids[-1] if finished_gw_ids else played_hist[-1][0])
        w_min_sum = 0.0
        w_npxg_sum, w_xa_sum, w_dc_sum, w_sv_sum = 0.0, 0.0, 0.0, 0.0
        for gw_id_h, h in played_hist:
            age = max(0, ref_gw_ewma - gw_id_h)
            w = math.exp(-ewma_lam * age)
            w_min_sum += w * h['min']
            npxg_h = max(0.0, h['xg'] - (h['pen_att'] * 0.78 if NPXG_SOURCE == "calc" else 0.0))
            w_npxg_sum += w * npxg_h
            w_xa_sum += w * h['xa']
            w_dc_sum += w * h['dc']
            w_sv_sum += w * h['sv']
        w_m90 = max(w_min_sum / 90.0, 1e-6)
        act_m90 = minuty / 90.0
        npxg90_eff = ((w_npxg_sum / w_m90) * act_m90 + pr['xg'] * (PRIOR_ATK / 90.0)) / (act_m90 + (PRIOR_ATK / 90.0))
        xa90_eff = ((w_xa_sum / w_m90) * act_m90 + pr['xa'] * (PRIOR_ATK / 90.0)) / (act_m90 + (PRIOR_ATK / 90.0))
        defcon90_eff = ((w_dc_sum / w_m90) * act_m90 + pr['dc'] * (PRIOR_DC / 90.0)) / (act_m90 + (PRIOR_DC / 90.0))
        saves90_eff = ((w_sv_sum / w_m90) * act_m90 + pr['sv'] * (PRIOR_DC / 90.0)) / (act_m90 + (PRIOR_DC / 90.0))
    else:
        npxg90_eff = (float(p['NPxG']) + pr['xg'] * (PRIOR_ATK / 90.0)) / ((minuty + PRIOR_ATK) / 90.0)
        xa90_eff = (float(p['xA']) + pr['xa'] * (PRIOR_ATK / 90.0)) / ((minuty + PRIOR_ATK) / 90.0)
        defcon90_eff = (float(p['DefCon']) + pr['dc'] * (PRIOR_DC / 90.0)) / ((minuty + PRIOR_DC) / 90.0)
        saves90_eff = (float(p['Obrony']) + pr['sv'] * (PRIOR_DC / 90.0)) / ((minuty + PRIOR_DC) / 90.0)

    bonus90_eff = (float(p['Bonus']) + pr['bon'] * (PRIOR_BON / 90.0)) / ((minuty + PRIOR_BON) / 90.0)
    yc90_eff = (float(p['ZK']) + pr['yc'] * (PRIOR_CRD / 90.0)) / ((minuty + PRIOR_CRD) / 90.0)
    rc90_eff = (float(p['CzK']) + pr['rc'] * (PRIOR_CRD / 90.0)) / ((minuty + PRIOR_CRD) / 90.0)

    xgc90_team = (team_to_xga.get(klub, 0.0) / club_m) if club_m > 0 else mean_xgc90

    # Ryzyko zawieszenia za 4 ŻK (do GW19 -> 1 mecz) lub 9 ŻK (do GW32 -> 2 mecze)
    yc_risk = ''
    if zk_p == 4 and next_gw_num <= 19:
        yc_risk = 'YC4'
    elif zk_p == 9 and next_gw_num <= 32:
        yc_risk = 'YC9'

    p_yc_match = 1.0 - math.exp(-yc90_eff * (x_mins_base / 90.0))
    prob_at_risk = 1.0 if yc_risk else 0.0
    ban_queue = [0.0, 0.0]

    gw_xpts_dict = {}
    gw_details = {}
    for gw_num in planer_gws:
        fx = team_fixtures.get(klub, {}).get(gw_num, {'text': '', 'opp': '', 'ha': '', 'fdr_atk': 0, 'fdr_def': 0, 'matches': []})
        avail_base = calc_gw_avail(status_p, chance_p, ret_date, gw_num)

        tot_brk = [0.0] * 9
        tot_var = 0.0
        tot_cs_var = 0.0
        cs_list = []
        xgc_sum = 0.0
        exp_g1_gw = 0.0
        xgc1_gw = 0.0
        if fx['matches']:
            for m_idx, (o, h) in enumerate(fx['matches']):
                p_susp_match = min(0.95, ban_queue[0])
                ban_queue[0] = ban_queue[1]
                ban_queue[1] = 0.0
                avail = avail_base * (1.0 - p_susp_match)

                m_brk, m_cs, m_xgc, m_var, m_cs_sd, m_exp_g = calc_match_xpts(
                    poz, p_start, m_start, p_sub, m_sub, avail, npxg90_eff, xa90_eff,
                    defcon90_eff, saves90_eff, bonus90_eff, yc90_eff, rc90_eff,
                    xgc90_team, o, h, is_pen=is_pen_p
                )
                for k_i in range(9):
                    tot_brk[k_i] += m_brk[k_i]
                tot_var += m_var
                tot_cs_var += m_cs_sd * m_cs_sd
                cs_list.append(m_cs)
                xgc_sum += m_xgc
                if m_idx == 0:
                    exp_g1_gw = m_exp_g
                    xgc1_gw = m_xgc

                if prob_at_risk > 0.001 and avail_base > 0.1 and x_mins_base > 10.0:
                    if yc_risk == 'YC4' and gw_num <= 19:
                        p_trig = prob_at_risk * avail_base * p_yc_match
                        prob_at_risk = max(0.0, prob_at_risk - p_trig)
                        ban_queue[0] += p_trig
                    elif yc_risk == 'YC9' and gw_num <= 32:
                        p_trig = prob_at_risk * avail_base * p_yc_match
                        prob_at_risk = max(0.0, prob_at_risk - p_trig)
                        ban_queue[0] += p_trig
                        ban_queue[1] += p_trig

        gw_tot = sum(tot_brk)
        cs_gw = (1.0 - float(np.prod([1.0 - c for c in cs_list]))) if cs_list else 0.0
        brk_round = [round(v, 2) for v in tot_brk]
        gw_sd = round(math.sqrt(max(0.0, tot_var)), 2)
        gw_cs_sd = round(math.sqrt(max(0.0, tot_cs_var)), 2)
        gw_xpts_dict[str(gw_num)] = {'t': round(gw_tot, 2), 'b': brk_round, 'v': round(tot_var, 2), 'cv': gw_cs_sd}
        gw_details[gw_num] = {
            'fx': fx, 'tot': gw_tot, 'brk': brk_round, 'cs': cs_gw, 'xgc': xgc_sum, 'sd': gw_sd,
            'exp_g1': exp_g1_gw, 'xgc1': xgc1_gw
        }

    # Zdyskontowana suma 6 kolejek (GW_DECAY ** k)
    xpts_6gw_sum = sum(gw_details[g]['tot'] * (GW_DECAY ** idx_g) for idx_g, g in enumerate(rolling_gws) if g in gw_details)
    planer_xpts_map[zaw] = {
        'x6': round(xpts_6gw_sum, 2),
        'xm': int(round(x_mins_base)),
        'gws': gw_xpts_dict
    }
    # Skaner BUK (wartości dla pierwszego meczu w kolejce, bez zaniżania przez karę za pudło karnego)
    if minuty >= 90.0 and poz in ('DEF', 'MID', 'FWD'):
        gd1_b = gw_details.get(rolling_gws[0], {'fx': {'text': 'BLANK', 'opp': '', 'ha': '', 'fdr_atk': 0, 'matches': []}, 'brk': [0.0]*9, 'xgc': 0.0, 'exp_g1': 0.0, 'xgc1': 0.0}) if rolling_gws else {'fx': {'text': 'BLANK', 'opp': '', 'ha': '', 'fdr_atk': 0, 'matches': []}, 'brk': [0.0]*9, 'xgc': 0.0, 'exp_g1': 0.0, 'xgc1': 0.0}
        fx1_b = gd1_b['fx']
        opp1_b = fx1_b['opp']
        xgc_opp_b = round(float(gd1_b.get('xgc1', 0.0)), 2)
        ppda_opp_b = round(float(short_to_ppda.get(opp1_b, 0.0)), 2) if opp1_b else 0.0
        xg_tot_b = float(p['xG'])
        g_tot_b = int(p['G'])
        xg90_b = (xg_tot_b / minuty) * 90.0
        g90_b = (g_tot_b / minuty) * 90.0
        def90_b = xg90_b - g90_b
        deftot_b = xg_tot_b - g_tot_b
        exp_g1_b = float(gd1_b.get('exp_g1', 0.0))
        p_goal_b = (1.0 - math.exp(-exp_g1_b)) * 100.0 if exp_g1_b > 0 else 0.0
        fair_odds_b = round(100.0 / p_goal_b, 2) if p_goal_b >= 1.0 else 0.0
        has_fix_b = bool(fx1_b.get('matches'))
        active_b = (status_p != 'u' and chance_p > 0 and has_fix_b)
        if active_b and def90_b >= 0.25 and xgc_opp_b > mean_xgc90 and 0 < ppda_opp_b < med_ppda:
            setup_b, setup_rank_b = "🔥 KANDYDAT NA GOLA", 2
        elif active_b and def90_b >= 0.15 and (xgc_opp_b > mean_xgc90 or (0 < ppda_opp_b < med_ppda)):
            setup_b, setup_rank_b = "⚡ BLISKI GOLA", 1
        else:
            setup_b, setup_rank_b = "", 0
        buk_rows.append({
            'Zawodnik': zaw, 'Klub': klub, 'Pozycja': poz, 'Cena': round(cena_p, 1),
            'Minuty': int(minuty), 'Min_L5': int(min_l5), 'xG_L5': round(xg_l5, 2),
            'Mecz': fx1_b['text'] or 'BLANK', 'FDR_Atk': int(fx1_b.get('fdr_atk', 0)) if has_fix_b else 0,
            'xG': round(xg_tot_b, 2), 'G': g_tot_b, 'xG90': round(xg90_b, 2),
            'Def_90': round(def90_b, 2), 'Def_Tot': round(deftot_b, 2),
            'xGC_Opp': xgc_opp_b, 'PPDA_Opp': ppda_opp_b,
            'P_Goal': round(p_goal_b, 1), 'Fair_Odds': fair_odds_b,
            'Setup': setup_b, 'Setup_Rank': setup_rank_b,
            'status': status_p, 'chance': chance_p, 'news': news_p, 'is_pen': is_pen_p
        })
    # Filtr wejściowy do Kokpitu (>=50 min średnio w sezonie, w L5 LUB powrót >=60 min w ostatniej kolejce; GW0 pokazuje całą kadrę)
    if total_club_matches > 0 and (minuty <= 0 or (sr_min < 50.0 and sr_min_l5 < 50.0 and last_min < 60)):
        continue

    posiadanie = float(p['Posiadanie'])
    cena = float(p['Cena'])
    xgi90 = ((float(p['NPxG']) + float(p['xA'])) / minuty * 90.0) if minuty > 0 else 0.0
    xgi90_l5 = ((xg_l5 + xa_l5) / min_l5 * 90.0) if min_l5 > 0 else 0.0

    if not l5_gws or min_l5 < 90.0:
        trend_code, trend_icon = "LOW_MIN", "⏸️"
    elif xgi90 > 0:
        if xgi90_l5 >= xgi90 * 1.20 and (xgi90_l5 - xgi90) >= 0.05:
            trend_code, trend_icon = "UP", "📈"
        elif xgi90_l5 <= xgi90 * 0.80 and (xgi90 - xgi90_l5) >= 0.05:
            trend_code, trend_icon = "DOWN", "📉"
        else:
            trend_code, trend_icon = "STABLE", "➡️"
    else:
        trend_code, trend_icon = ("UP", "📈") if xgi90_l5 >= 0.10 else ("STABLE", "➡️")

    if poz == "FWD": w1 = "🔥 Elita" if xgi90 >= 0.6 else ("✅ Grywalny" if xgi90 >= 0.4 else "❌ Odrzuć")
    elif poz == "MID": w1 = "🔥 Elita" if xgi90 >= 0.5 else ("✅ Grywalny" if xgi90 >= 0.3 else "❌ Odrzuć")
    elif poz == "DEF": w1 = "🔥 Elita" if xgi90 >= 0.25 else ("✅ Grywalny" if xgi90 >= 0.1 else "❌ Odrzuć")
    else: w1 = "🧤 Bramkarz"

    ocena_obr = "Brak Danych" if (club_m <= 0 or xgc90_team == 0) else ("🛡️ Mur (xGC < 1.30)" if xgc90_team <= 1.3 else "⚠️ Dziurawi")

    if poz in ["DEF", "GKP"]: w2 = "Brak Danych" if club_m <= 0 else ("✅ Solidny Tył" if xgc90_team <= 1.3 else "❌ Dziurawa obrona")
    elif poz in ["MID", "FWD"]: w2 = "🔥 Elita!" if xgi90 >= 0.5 else ("✅ Grywalny" if xgi90 >= 0.35 else "❌ Za słabe xGI")
    else: w2 = "❓ Zła pozycja"

    status_eo = "🗡️ Super Diff (Miecz)" if posiadanie < 0.10 else "🛡️ Szablon (Tarcza)"

    m_list = []
    xpts_6_list = []
    for gw_num in rolling_gws:
        gd = gw_details[gw_num]
        fx = gd['fx']
        fdr_pos = (fx['fdr_atk'] if poz in ["MID", "FWD"] else fx['fdr_def']) if fx['matches'] else 0
        m_list.append({
            'text': fx['text'], 'opp': fx['opp'], 'ha': fx['ha'],
            'xgc': round(gd['xgc'], 2), 'fdr': fdr_pos, 'xp': round(gd['tot'], 2)
        })
        xpts_6_list.append({'gw': f"GW{gw_num}", 'xp': round(gd['tot'], 2), 'fx': fx['text'] or 'BLANK'})

    while len(m_list) < 6:
        m_list.append({'text': '', 'opp': '', 'ha': '', 'xgc': 0.0, 'fdr': 0, 'xp': 0.0})

    opp1 = m_list[0]['opp']
    szyfr, scenariusz, _, xpts_boost1 = get_scenario_for_opp(opp1)

    gd1 = gw_details.get(rolling_gws[0], {'tot': 0.0, 'brk': [0.0]*9, 'cs': 0.0}) if rolling_gws else {'tot': 0.0, 'brk': [0.0]*9, 'cs': 0.0}
    brk1 = gd1['brk']
    xpts_gw1 = round(gd1['tot'], 2)
    szansa_cs = gd1['cs']

    if l5_gws and sr_min >= 50.0 and sr_min_l5 < 35.0:
        status_min = "⚠️ Spadek minut (L5)"
    elif sr_min >= 70.0 or sr_min_l5 >= 70.0:
        status_min = "🟢 Pewniak (>70m)"
    else:
        status_min = "🟡 Rotacja (50-70m)"

    kokpit_rows.append({
        'Zawodnik': zaw, 'Klub': klub, 'Cena': round(cena, 1), 'Minuty': int(minuty),
        'xMins': int(round(x_mins_base)),
        'xGI90': round(xgi90, 2),
        'DefCon90': round(float(p['DefCon90']), 1),
        'Min_L5': int(min_l5), 'xG_L5': round(xg_l5, 2), 'xGI90_L5': round(xgi90_l5, 2),
        'Trend_Code': trend_code, 'Trend_Icon': trend_icon,
        'xGC90_Team': round(xgc90_team, 2), 'Werdykt1': w1,
        'Ocena_Obrony': ocena_obr, 'Szansa_CS': round(szansa_cs * 100, 1),
        'xPts_GW': xpts_gw1, 'xPts_GW_Brk': brk1, 'xPts_GW_SD': round(gd1.get('sd', 0.0), 2),
        'xPts_Atk1': round(brk1[1] + brk1[2], 2),
        'xPts_Def1': round(brk1[3] + brk1[4] + brk1[6], 2),
        'xPts_DC1': round(brk1[5], 2),
        'xPts_Bon1': round(brk1[7] + brk1[8], 2),
        'Pozycja': poz, 'Posiadanie': round(posiadanie * 100, 1), 'Werdykt2': w2, 'Status_EO': status_eo,
        'm1': m_list[0], 'm2': m_list[1], 'm3': m_list[2], 'm4': m_list[3], 'm5': m_list[4], 'm6': m_list[5],
        'xPts_6GW': round(xpts_6gw_sum, 2), 'xPts_6_List': xpts_6_list,
        'xPts_Val': round(xpts_6gw_sum / max(cena, 3.5), 2),
        'Radar': '', 'Status_Min': status_min,
        'Szyfr': szyfr, 'Scenariusz': scenariusz, 'Booster': xpts_boost1,
        'status': status_p, 'chance': chance_p, 'news': news_p,
        'is_pen': int(p['is_pen']), 'is_setp': int(p['is_setp'])
    })

# Dynamiczna kalibracja progów Radaru osobno dla każdej pozycji (przeskalowane pod GW_DECAY = 0.88)
radar_floors = {
    'GKP': (15.0, 12.0), 'DEF': (16.5, 12.5), 'MID': (19.5, 14.0), 'FWD': (19.5, 14.0)
}
radar_cuts = {}
for pz in ['GKP', 'DEF', 'MID', 'FWD']:
    vals = [r['xPts_6GW'] for r in kokpit_rows if r['Pozycja'] == pz and r['xPts_6GW'] > 0]
    f_hi, f_lo = radar_floors[pz]
    if len(vals) >= 6:
        p80 = max(f_hi, float(np.percentile(vals, 80)))
        p35 = max(f_lo, float(np.percentile(vals, 35)))
    else:
        p80, p35 = f_hi, f_lo
    radar_cuts[pz] = (round(p80, 1), round(p35, 1))

for r in kokpit_rows:
    v6 = r['xPts_6GW']
    hi_cut, lo_cut = radar_cuts.get(r['Pozycja'], (25.0, 18.0))
    if v6 <= 0:
        r['Radar'] = "Brak Danych"
    elif v6 >= hi_cut:
        r['Radar'] = "🛒 Priorytet Kupna"
    elif v6 >= lo_cut:
        r['Radar'] = "✅ Dobra Opcja"
    else:
        r['Radar'] = "❌ Pozbądź się"

kokpit_rows.sort(key=lambda x: x['xPts_6GW'], reverse=True)

# ==============================================================================
# 5. SKANER WILDCARD I FREE HIT (filtr WC: min. 3/5 kolejek >= MEDIANA)
# ==============================================================================
at_vals, top5_labels = [], []
for gw_i in range(1, 39):
    sorted_clubs = sorted(chip_scores_by_gw[gw_i], key=lambda x: x[2], reverse=True)
    if total_club_matches < 100:
        at_vals.append(0.0)
        top5_labels.append("—")
    else:
        at_vals.append(float(sum(x[2] for x in sorted_clubs[:5])))
        top5_labels.append(", ".join([f"{x[0]} ({x[1]})" for x in sorted_clubs[:5]]))

def _calc_half_stats(sub_at, sub_aw):
    valid_at = [x for x in sub_at if x > 0]
    valid_aw = [x for x in sub_aw if x > 0]
    if len(valid_at) < 2:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    avg_fh = float(np.mean(valid_at))
    std_fh = float(np.std(valid_at, ddof=1))
    med_fh = float(np.median(valid_at))
    avg_wc = float(np.mean(valid_aw)) if len(valid_aw) >= 2 else avg_fh
    std_wc = float(np.std(valid_aw, ddof=1)) if len(valid_aw) >= 2 else std_fh
    return avg_fh, std_fh, med_fh, avg_wc, std_wc

aw_vals = [0.0 if at_vals[i] == 0 else float(np.mean(at_vals[i:min(38, i+5)])) for i in range(38)]

avg_fh_1, std_fh_1, med_fh_1, avg_wc_1, std_wc_1 = _calc_half_stats(at_vals[:19], aw_vals[:19])
avg_fh_2, std_fh_2, med_fh_2, avg_wc_2, std_wc_2 = _calc_half_stats(at_vals[19:], aw_vals[19:])

if next_gw_num <= 19:
    avg_at_19, std_at_19, med_at_37 = avg_fh_1, std_fh_1, med_fh_1
    avg_aw_37, std_aw_37 = avg_wc_1, std_wc_1
    half_label_txt = "I rundy"
else:
    avg_at_19, std_at_19, med_at_37 = avg_fh_2, std_fh_2, med_fh_2
    avg_aw_37, std_aw_37 = avg_wc_2, std_wc_2
    half_label_txt = "II rundy"

scanner_rows = []
for i in range(38):
    gw_i = i + 1
    at_v, aw_v = at_vals[i], aw_vals[i]
    window_5 = at_vals[i:min(38, i+5)]

    if gw_i <= 19:
        avg_fh, std_fh, med_fh, avg_wc, std_wc = avg_fh_1, std_fh_1, med_fh_1, avg_wc_1, std_wc_1
    else:
        avg_fh, std_fh, med_fh, avg_wc, std_wc = avg_fh_2, std_fh_2, med_fh_2, avg_wc_2, std_wc_2

    if at_v == 0: fh_verdict = "⏳ Trwa zbieranie danych (Odblokowanie po GW5)"
    elif at_v >= (avg_fh + std_fh): fh_verdict = "💣 WYBUCHOWA - Rozważ Free Hit!"
    elif at_v >= avg_fh: fh_verdict = "✅ Dobry moment na atak"
    else: fh_verdict = "⚠️ Trudna (Giganci grają ze sobą)"

    req_good = max(1, int(math.ceil(len(window_5) * 0.6)))
    cnt_good = sum(1 for x in window_5 if x >= med_fh)
    if aw_v == 0: wc_verdict = "⏳ Trwa zbieranie danych..."
    elif len(window_5) <= 2: wc_verdict = "🏁 Końcówka sezonu (1–2 GW do końca)"
    elif aw_v >= (avg_wc + std_wc) and cnt_good >= req_good: wc_verdict = "💣 ODPALAJ WILDCARD!"
    elif aw_v >= avg_wc and cnt_good >= req_good: wc_verdict = "✅ Długoterminowa autostrada"
    else: wc_verdict = "⚠️ Trudny kalendarz (Nie używaj WC)"

    scanner_rows.append({
        'GW': gw_i, 'Data': gw_meta[i]['date'] if i < len(gw_meta) else '',
        'FH_Score': round(at_v, 2), 'FH_Verdict': fh_verdict,
        'WC_Score': round(aw_v, 2), 'WC_Verdict': wc_verdict,
        'Top5_Kluby': top5_labels[i]
    })

# ==============================================================================
# 6. DOMYŚLNY STAN PLANERA I SERIALIZACJA DANYCH DO JSON
# ==============================================================================
default_planer_squad = [
    {"player": resolve_official_name("Caoimhin Kelleher"), "status": "", "outGw": ""},
    {"player": resolve_official_name("Lukás Hornícek"), "status": "", "outGw": "10"},
    {"player": resolve_official_name("Michael Kayode"), "status": "", "outGw": "12"},
    {"player": resolve_official_name("Riccardo Calafiori"), "status": "", "outGw": ""},
    {"player": resolve_official_name("Maxim De Cuyper"), "status": "", "outGw": ""},
    {"player": resolve_official_name("Leif Davis"), "status": "", "outGw": ""},
    {"player": resolve_official_name("Timothy Castagne"), "status": "", "outGw": "11"},
    {"player": resolve_official_name("Bryan Mbeumo"), "status": "", "outGw": ""},
    {"player": resolve_official_name("Marcus Tavernier"), "status": "", "outGw": ""},
    {"player": resolve_official_name("Cole Palmer"), "status": "", "outGw": ""},
    {"player": resolve_official_name("Pascal Groß"), "status": "", "outGw": ""},
    {"player": resolve_official_name("Jack Rudoni"), "status": "", "outGw": ""},
    {"player": resolve_official_name("Thierno Barry"), "status": "", "outGw": ""},
    {"player": resolve_official_name("Gonzalo García"), "status": "", "outGw": "11"},
    {"player": resolve_official_name("Erling Haaland"), "status": "", "outGw": ""},
]
default_planer_targets = [
    {"player": resolve_official_name("Alexander Isak"), "status": "💎 Premium", "inGw": "11"},
    {"player": resolve_official_name("Djordje Petrovic"), "status": "💎 Premium", "inGw": "10"},
    {"player": resolve_official_name("Jay Dasilva"), "status": "🪵 Słup", "inGw": "11"},
    {"player": resolve_official_name("James Justin"), "status": "♻️ Rotacja", "inGw": "12"},
    {"player": resolve_official_name("Nicolas Jackson"), "status": "🪵 Słup", "inGw": "14"},
]

pl_cols = ['team', 'Skrót', 'matches', 'wins', 'draws', 'loses', 'goals', 'ga', 'points',
           'xG', 'NPxG', 'xGA', 'NPxGA', 'PPDA', 'OPPDA', 'Taktyczne xGC90', 'xGD', 'FDR']
df_pl_out = df_clubs[pl_cols].copy()
for c in ['xG', 'NPxG', 'xGA', 'NPxGA', 'PPDA', 'OPPDA', 'Taktyczne xGC90', 'xGD']:
    df_pl_out[c] = df_pl_out[c].round(2)

players_cols = [
    'player', 'team', 'Pozycja', 'Cena', 'status', 'chance', 'news',
    'apps', 'min', 'G', 'A', 'xG', 'NPxG', 'xA', 'xGChain', 'xG90', 'xA90',
    'DefCon', 'DefCon90', 'Obrony', 'Bonus', 'BPS90', 'ZK', 'Posiadanie'
]
df_players_out = df_players[players_cols].copy()
for c in ['xG', 'NPxG', 'xA', 'xGChain', 'xG90', 'xA90', 'BPS90']:
    df_players_out[c] = df_players_out[c].round(2)
df_players_out['DefCon90'] = df_players_out['DefCon90'].round(1)
df_players_out['Cena'] = df_players_out['Cena'].round(1)
# Rekalibracja FDR Atak (Taktyczne xGC90) i FDR Obrona (NPxG/90) do skali bazowej 1-4 (percentyle 20/30/30/20)
import re as _re_fdr

_fdr_atk_vals = df_pl_out['Skrót'].map(dict(zip(df_clubs['Skrót'], df_clubs['FDR_Atak']))).tolist()
_fdr_def_vals = df_pl_out['Skrót'].map(dict(zip(df_clubs['Skrót'], df_clubs['FDR_Obrona']))).tolist()

_short_fdr_atk = dict(zip(df_pl_out['Skrót'], _fdr_atk_vals))
_short_fdr_def = dict(zip(df_pl_out['Skrót'], _fdr_def_vals))
_team_fdr_atk = dict(zip(df_pl_out['team'], _fdr_atk_vals))
_team_fdr_def = dict(zip(df_pl_out['team'], _fdr_def_vals))

def _match_fdr_from_text(text, opp, ha, kind):
    """Średnia klasa FDR z meczów w tekście komórki (np. 'ARS-H + MCI-A'). kind: 'atk' | 'def' | 'ovr'."""
    pairs = _re_fdr.findall(r'([A-Z]{3})-([HA])', str(text or ''))
    if not pairs and opp:
        pairs = [(opp, ha)]
    if not pairs:
        return 0
    vals = [_fdr_cls(kind, o, h) for o, h in pairs]
    return int(round(sum(vals) / len(vals)))

for _row in fdr_matrix:
    if _row['Klub'] in _team_fdr_atk:
        _row['FDR_Atak'] = _team_fdr_atk[_row['Klub']]
        _row['FDR_Obrona'] = _team_fdr_def[_row['Klub']]
    for _fx in _row.get('fixtures', []):
        _fx['fdr_atk'] = _match_fdr_from_text(_fx.get('text'), _fx.get('opp'), _fx.get('ha'), 'atk')
        _fx['fdr_def'] = _match_fdr_from_text(_fx.get('text'), _fx.get('opp'), _fx.get('ha'), 'def')

for _sh, _gw_dict in team_fixtures_short.items():
    for _gw_k, _fx in _gw_dict.items():
        _fx['fdr_atk'] = _match_fdr_from_text(_fx.get('text'), _fx.get('opp'), _fx.get('ha'), 'atk')
        _fx['fdr_def'] = _match_fdr_from_text(_fx.get('text'), _fx.get('opp'), _fx.get('ha'), 'def')

for _kr in kokpit_rows:
    _bmap = 'atk' if _kr.get('Pozycja') in ('MID', 'FWD') else 'def'
    for _mi in ('m1', 'm2', 'm3', 'm4', 'm5', 'm6'):
        _m = _kr.get(_mi)
        if isinstance(_m, dict):
            _m['fdr'] = _match_fdr_from_text(_m.get('text'), _m.get('opp'), _m.get('ha'), _bmap)

if 'buk_rows' in globals():
    for _br in buk_rows:
        _br['FDR_Atk'] = _match_fdr_from_text(_br.get('Mecz'), '', '', 'atk')
def _safe_json_clean(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {k: _safe_json_clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_safe_json_clean(v) for v in obj]
    return obj

def _safe_json_dumps(obj):
    return json.dumps(_safe_json_clean(obj), allow_nan=False)

json_pl = df_pl_out.to_json(orient='records')
json_players = df_players_out.to_json(orient='records')
json_catalog = df_all_catalog.to_json(orient='records')
json_fdr = _safe_json_dumps(fdr_matrix)
json_team_fix_short = _safe_json_dumps(team_fixtures_short)
json_gw_meta = _safe_json_dumps(gw_meta)
buk_rows.sort(key=lambda x: (x['Setup_Rank'], x['P_Goal'], x['Def_90']), reverse=True)
json_kokpit = _safe_json_dumps(kokpit_rows)
json_buk = _safe_json_dumps(buk_rows)
json_planer_xpts = _safe_json_dumps(planer_xpts_map)
json_radar_cuts = _safe_json_dumps(radar_cuts)
json_rolling_gws = _safe_json_dumps([f"GW{g}" for g in rolling_gws] + [""] * (6 - len(rolling_gws)))
json_planer_gws = _safe_json_dumps(planer_gws)
json_scanner = _safe_json_dumps(scanner_rows)
json_chip_matrix = _safe_json_dumps(chip_matrix)
json_def_squad = _safe_json_dumps(default_planer_squad)
json_def_targets = _safe_json_dumps(default_planer_targets)

print("5/5 Budowanie pliku index.html...")
# Teksty podpowiedzi (ⓘ) dla FDR - zależne od trybu (bez apostrofów: trafiają do JS w pojedynczych cudzysłowach)
if FDR_MODEL == "v2":
    _dg = fdr_v2['diag']
    _t1, _t2 = FDR_THRESHOLDS
    takt_tip_body = (f"Oczekiwane gole stracone przeciw <b>przeciętnemu atakowi</b> na neutralnym boisku, po korekcie o terminarz i skurczeniu do średniej "
        f"(ocena = {int(round((1 - _dg['w_g']) * 100))}% xGA + {int(round(_dg['w_g'] * 100))}% gole stracone, zaufanie do oceny {int(round(_dg['rho_d'] * 100))}%). "
        "<b>Im wyższa wartość, tym łatwiej o gole przeciw tej drużynie.</b>")
    fdr_tip_pl = (f"Trudność rywala na neutralnym boisku, skala <b>1 = najłatwiejszy, 5 = najtrudniejszy</b>, liczona w punktach FPL na mecz "
        f"(klasy: Δ ≥ +{_t2:.2f} → 1, ≥ +{_t1:.2f} → 2, ±{_t1:.2f} → 3, ≤ −{_t1:.2f} → 4, ≤ −{_t2:.2f} → 5). Dom i wyjazd są uwzględnione w kalendarzu.")
    fdr_tip_all = ("Ogólna trudność meczu: średnia z trudności dla ataku i dla obrony, w punktach FPL na mecz względem przeciętnego rywala. "
        f"Skala 1–5, <b>miejsce meczu wchodzi do modelu</b> (gospodarz strzela ok. {int(round((_dg['eta'] ** 2 - 1) * 100))}% więcej niż gość), bez stałego +1 za wyjazd.")
    fdr_tip_atk = (f"Trudność dla graczy ofensywnych: o ile punktów FPL na mecz mniej (lub więcej) można się spodziewać niż przeciw przeciętnej obronie. "
        f"Liczone z siły obrony rywala i miejsca meczu; baza ofensywna ok. {_dg['K']:.1f} pkt na mecz. <b>Im wyższa (1–5), tym trudniej o punkty w ataku.</b>")
    fdr_tip_def = ("Trudność dla obrońców i bramkarzy: zmiana oczekiwanych punktów FPL z czystego konta i straconych goli (rozkład Poissona) względem przeciętnego rywala, "
        "z siły ataku rywala i miejsca meczu. <b>Im wyższa (1–5), tym trudniej o czyste konto.</b>")
else:
    _w_pct = int(round(_w_fdr * 100)); _x_pct = 100 - _w_pct
    _mix_def = f"{_x_pct}% xGA + {_w_pct}% gole stracone na mecz" if _w_pct > 0 else "xGA na mecz"
    _mix_att = f"{_x_pct}% xG + {_w_pct}% gole strzelone na mecz" if _w_pct > 0 else "xG na mecz"
    if FDR_USE_PPDA_MOD:
        takt_tip_body = (f"Siła obrony rywala do FDR Atak: <b>({_mix_def}) × mnożnik stylu</b>:<br>"
            "• ostry pressing (&lt;11) + szczelna obrona (&lt;1.2) → <b>×0.85</b><br>• ostry pressing (&lt;11) + dziurawa obrona (≥1.2) → <b>×1.20</b><br>"
            "• głęboki blok (&gt;14) + szczelna obrona (&lt;1.2) → <b>×0.90</b><br>• głęboki blok (&gt;14) + słaba obrona (≥1.2) → <b>×1.05</b>.")
    else:
        takt_tip_body = (f"Siła obrony rywala do FDR Atak: <b>{_mix_def}</b>. Częściowa regresja do goli ogranicza wpływ szczęścia i pecha w małej próbce. "
            "Dawny mnożnik PPDA jest wyłączony (FDR_USE_PPDA_MOD). <b>Im wyższa wartość, tym łatwiej o gole przeciw tej drużynie.</b>")
    fdr_tip_pl = "Wskaźnik trudności rywala (<b>1 = najłatwiejszy, 4 = najtrudniejszy</b>; w meczu wyjazdowym +1, maks. 5): ranking klubów wg siły netto (siła ataku − siła obrony)."
    fdr_tip_all = (f"Ogólna trudność rywala: ranking klubów wg siły netto (<b>{_mix_att}</b> minus <b>{_mix_def}</b>). "
        "Skala bazowa 1–4 (20/30/30/20% klubów), <b>na wyjeździe +1, maks. 5</b>. Im wyższa liczba, tym trudniejszy mecz.")
    fdr_tip_atk = (f"Trudność meczu dla graczy ofensywnych na podstawie <b>Taktycznego xGC90</b> rywala (<b>{_mix_def}</b>; skala bazowa 1–4, +1 na wyjeździe). "
        "<b>Im wyższa (1–5), tym trudniej o punkty w ataku.</b>")
    fdr_tip_def = (f"Trudność meczu dla obrońców i bramkarzy na podstawie siły ataku rywala (<b>{_mix_att}</b>; skala bazowa 1–4, +1 na wyjeździe). "
        "<b>Im wyższa (1–5), tym trudniej o czyste konto.</b>")

# Teksty podpowiedzi (ⓘ) dla NPxG / NPxGA - zależne od trybu (bez apostrofów: trafiają do JS w pojedynczych cudzysłowach)
_n_us = len(understat_ovr)
_us_txt = f"Dane z Understat (wklejone ręcznie) dla {_n_us}/{len(df_clubs)} klubów. " if _n_us > 0 else ""
if NPXG_SOURCE == "calc":
    npxg_tip_body = _us_txt + "Oczekiwane bramki drużyny bez rzutów karnych (wyliczone przez skrypt z PitchAPI i karnych z FPL)."
    npxga_tip_body = _us_txt + "Oczekiwane bramki stracone bez rzutów karnych (wyliczone przez skrypt z PitchAPI na podstawie NPxG rywali)."
else:
    _rest = " Pozostałe kluby: równe xG." if _n_us > 0 else ""
    npxg_tip_body = _us_txt + "Tryb tymczasowy: <b>NPxG = xG</b> (do czasu naprawy danych NPxG w Understat)." + _rest
    _rest_a = " Pozostałe kluby: równe xGA." if _n_us > 0 else ""
    npxga_tip_body = _us_txt + "Tryb tymczasowy: <b>NPxGA = xGA</b> (do czasu naprawy danych NPxG w Understat)." + _rest_a

html_app = f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>FPL Plik</title>
<style>
  :root {{ --excel-green: #107c41; --excel-border: #d4d4d4; --bg-soft: #eef2f0; }}
  * {{ box-sizing: border-box; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }}
  body {{ margin: 0; padding: 0; background: #f8f9fa; color: #222; display: flex; flex-direction: column; height: 100vh; }}

  .top-bar {{
    background: var(--excel-green); color: white; padding: 10px 18px;
    display: flex; align-items: center; justify-content: space-between; font-weight: 600; font-size: 15px; flex-wrap: wrap; gap: 8px;
  }}
  .top-bar .badge {{ background: rgba(255,255,255,0.18); padding: 4px 10px; border-radius: 4px; font-size: 12px; display: flex; align-items: center; flex-wrap: wrap; gap: 6px; }}

  .toolbar {{
    background: var(--bg-soft); border-bottom: 1px solid var(--excel-border); padding: 8px 14px;
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; font-size: 12.5px;
  }}
  .toolbar-group {{ display: flex; align-items: center; gap: 6px; }}
  .toolbar-group label {{ font-weight: 600; color: #333; }}
  .toolbar-group input, .toolbar-group select {{
    padding: 4px 8px; border: 1px solid #bbb; border-radius: 4px; font-size: 12.5px; background: white;
  }}
  .mode-btn, .act-btn {{
    padding: 5px 10px; border: 1px solid #aaa; background: white; border-radius: 4px;
    cursor: pointer; font-size: 12px; font-weight: 600; color: #333;
  }}
  .mode-btn.active, .act-btn.primary {{ background: var(--excel-green); color: white; border-color: var(--excel-green); }}
  .act-btn:hover {{ filter: brightness(0.95); }}
  .act-btn.danger {{ color: #a8071a; border-color: #ffa39e; background: #fff1f0; }}

  .info-icon {{
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 12px; font-weight: 700; margin-left: 3px; cursor: help;
    color: #107c41; opacity: 0.85; vertical-align: middle; padding: 0 2px;
    transition: opacity 0.12s, transform 0.12s;
  }}
  .info-icon:hover {{ opacity: 1; transform: scale(1.15); }}
  .top-bar .info-icon, .mode-btn.active .info-icon, th.gw-now .info-icon {{ color: #ffffff; opacity: 0.9; }}

  #fplTooltip {{
    display: none; position: fixed; z-index: 20000;
    background: #1e293b; color: #f8fafc; padding: 10px 13px; border-radius: 7px;
    font-size: 12.5px; line-height: 1.48; max-width: 350px; min-width: 200px;
    box-shadow: 0 10px 26px rgba(0,0,0,0.34); border: 1px solid rgba(255,255,255,0.14);
    pointer-events: none; text-align: left; font-weight: 400; white-space: normal;
  }}
  #fplTooltip b {{ color: #86efac; font-weight: 700; }}
  #fplTooltip .tip-title {{ font-weight: 700; color: #ffffff; margin-bottom: 5px; font-size: 13px; border-bottom: 1px solid rgba(255,255,255,0.16); padding-bottom: 3px; }}
  #fplTooltip .tip-muted {{ color: #cbd5e1; font-size: 11.5px; display: block; margin-top: 5px; }}
  .tip-grid {{ display: grid; grid-template-columns: 1fr auto; gap: 2px 14px; font-size: 12px; }}
  .tip-val {{ font-weight: 700; text-align: right; color: #e2e8f0; }}
  .tip-pos {{ color: #86efac; }}
  .tip-neg {{ color: #fca5a5; }}
  .tip-total {{ margin-top: 6px; padding-top: 5px; border-top: 1px solid rgba(255,255,255,0.18); display: flex; justify-content: space-between; font-weight: 700; font-size: 13px; color: #ffffff; }}

  .sheet-container {{ flex: 1; overflow: auto; background: white; }}
  .tab-view {{ display: none; width: 100%; height: 100%; flex-direction: column; }}
  .tab-view.active {{ display: flex; }}
  .table-scroll {{ flex: 1; overflow: auto; }}

  table.excel-table {{ border-collapse: collapse; width: max-content; min-width: 100%; font-size: 12.5px; }}
  table.excel-table th {{
    position: sticky; top: 0; background: #e6e6e6; color: #111; font-weight: 600;
    border: 1px solid #bdbdbd; padding: 6px 8px; text-align: center; cursor: pointer;
    user-select: none; z-index: 3; white-space: nowrap;
  }}
  table.excel-table th:hover {{ background: #d6d6d6; }}
  table.excel-table th.gw-now {{ background: #107c41; color: white; }}
  table.excel-table th.l5-hdr {{ background: #d9ead3; color: #0f5132; border-bottom: 2px solid #107c41; }}
  table.excel-table th.xpts-hdr {{ background: #d6eaf8; color: #0b4a7d; border-bottom: 2px solid #1b6ca8; }}
  table.excel-table td {{ border: 1px solid var(--excel-border); padding: 4px 7px; white-space: nowrap; text-align: right; }}
  table.excel-table td.text-left {{ text-align: left; font-weight: 500; }}
  table.excel-table td.text-center {{ text-align: center; }}
  table.excel-table tr:nth-child(even) td {{ background-color: #fafafa; }}
  table.excel-table tr:hover td {{ background-color: #e8f4ee !important; }}
  table.excel-table td.sticky-col, table.excel-table th.sticky-col {{
    position: sticky; left: 0; z-index: 2; background: #f3f2f1;
  }}
  table.excel-table th.sticky-col {{ z-index: 4; background: #dcdcdc; }}

  .xpts-cell {{
    font-weight: 700; color: #0b4a7d; background-color: #eef6fc !important;
    cursor: help; text-decoration: underline dotted rgba(11,74,125,0.45); text-underline-offset: 2px;
  }}
  .xpts-cell:hover {{ background-color: #d6eaf8 !important; }}
  .dc-hi {{ background-color: #e3f5e8 !important; color: #0f5132 !important; font-weight: 700; }}

  .st-dot {{
    display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px;
    vertical-align: middle; cursor: help; flex-shrink: 0;
  }}
  .st-ok {{ background: #16a34a; }}
  .st-75 {{ background: #eab308; box-shadow: 0 0 0 1px #a16207; }}
  .st-50 {{ background: #f97316; box-shadow: 0 0 0 1px #c2410c; }}
  .st-0  {{ background: #dc2626; box-shadow: 0 0 0 1px #991b1b; }}
  .tag-icon {{ margin-left: 3px; font-size: 11.5px; cursor: help; }}
  .btn-mini-in {{
    margin-left: 5px; padding: 0 5px; font-size: 11px; font-weight: 700; line-height: 17px;
    border: 1px solid #107c41; border-radius: 3px; background: #fff; color: #107c41;
    cursor: pointer; vertical-align: middle;
  }}
  .btn-mini-in:hover {{ background: #107c41; color: #fff; }}

  .l5-col {{ background-color: #f4faf5; }}
  .trend-UP {{ background-color: #d4edda !important; color: #0f5132 !important; font-weight: 700; }}
  .trend-DOWN {{ background-color: #f8d7da !important; color: #842029 !important; font-weight: 700; }}
  .trend-STABLE {{ background-color: #f4faf5 !important; color: #222; font-weight: 600; }}
  .trend-LOW_MIN {{ background-color: #fff3cd !important; color: #7a4f00 !important; font-weight: 600; }}
  .min-warn {{ background-color: #fff0c2 !important; color: #7a4f00 !important; font-weight: 700; }}

  .fdr-1 {{ background-color: #00B050 !important; color: #ffffff !important; font-weight: 700; text-align: center !important; }}
  .fdr-2 {{ background-color: #92D050 !important; color: #111111 !important; font-weight: 700; text-align: center !important; }}
  .fdr-3 {{ background-color: #FFFF00 !important; color: #111111 !important; font-weight: 700; text-align: center !important; }}
  .fdr-4 {{ background-color: #FF0000 !important; color: #ffffff !important; font-weight: 700; text-align: center !important; }}
  .fdr-5 {{ background-color: #C00000 !important; color: #ffffff !important; font-weight: 700; text-align: center !important; }}
  .fdr-0 {{ background-color: #eeeeee !important; color: #777777 !important; text-align: center !important; }}

  .xp-tier-5 {{ background-color: #009e49 !important; color: #ffffff !important; font-weight: 700; text-align: center !important; }}
  .xp-tier-4 {{ background-color: #7cc943 !important; color: #111111 !important; font-weight: 700; text-align: center !important; }}
  .xp-tier-3 {{ background-color: #fff066 !important; color: #111111 !important; font-weight: 700; text-align: center !important; }}
  .xp-tier-2 {{ background-color: #f8b4b4 !important; color: #7f1d1d !important; font-weight: 700; text-align: center !important; }}
  .xp-tier-0 {{ background-color: #eeeeee !important; color: #777777 !important; text-align: center !important; }}

  .scen-MD {{ background-color: #d4edda !important; color: #155724 !important; font-weight: 600; text-align: left !important; }}
  .scen-DD {{ background-color: #c3e6cb !important; color: #0f401b !important; font-weight: 600; text-align: left !important; }}
  .scen-MM {{ background-color: #fff3cd !important; color: #856404 !important; font-weight: 600; text-align: left !important; }}
  .scen-DM {{ background-color: #f8d7da !important; color: #721c24 !important; font-weight: 600; text-align: left !important; }}

  .verd-bomb {{ background-color: #d4edda !important; color: #0f5132 !important; font-weight: 700; text-align: left !important; }}
  .verd-ok {{ background-color: #e9f7ef !important; color: #1e7e34 !important; font-weight: 600; text-align: left !important; }}
  .verd-warn {{ background-color: #fceaea !important; color: #842029 !important; text-align: left !important; }}
  .gw-highlight td {{ border-top: 2px solid #107c41 !important; border-bottom: 2px solid #107c41 !important; }}

  .scanner-legend {{
    margin: 12px 14px; padding: 11px 15px; background: #f3f8f5;
    border: 1px solid #c5dfd0; border-left: 4px solid var(--excel-green);
    border-radius: 5px; font-size: 12.5px; line-height: 1.5; color: #222;
  }}
  .scanner-legend-title {{ font-weight: 700; color: #0f5132; margin-bottom: 5px; font-size: 13px; }}
  .scanner-legend ul {{ margin: 0; padding-left: 18px; }}
  .scanner-legend li {{ margin-bottom: 3px; }}

  .planer-wrap {{ display: flex; flex-direction: column; gap: 16px; padding: 12px 14px 28px; }}
  .planer-card {{ border: 1px solid #d0d7d3; border-radius: 6px; background: white; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
  .planer-card-hdr {{
    background: #eef4f0; padding: 8px 12px; display: flex; align-items: center; justify-content: space-between;
    border-bottom: 1px solid #d0d7d3; font-weight: 700; color: #107c41; font-size: 13.5px; flex-wrap: wrap; gap: 8px;
  }}
  .sec-divider-row td {{
    background: #dfeee5 !important; color: #0b5d30 !important; font-weight: 700 !important;
    text-align: left !important; padding: 7px 10px !important; border-top: 3px solid #107c41 !important;
    border-bottom: 2px solid #107c41 !important;
  }}

  tr.zone-GKP td:not(.cell-fix):not([class*="dec-"]):not(.xpts-cell) {{ background-color: #DAE3F3 !important; }}
  tr.zone-DEF td:not(.cell-fix):not([class*="dec-"]):not(.xpts-cell) {{ background-color: #FBE5D6 !important; }}
  tr.zone-MID td:not(.cell-fix):not([class*="dec-"]):not(.xpts-cell) {{ background-color: #EDEDED !important; }}
  tr.zone-FWD td:not(.cell-fix):not([class*="dec-"]):not(.xpts-cell) {{ background-color: #FFF2CC !important; }}
  tr.zone-NEW td:not(.cell-fix):not([class*="dec-"]):not(.xpts-cell) {{ background-color: #ffffff !important; }}

  tr.zone-GKP:hover td:not(.cell-fix):not([class*="dec-"]):not(.xpts-cell) {{ background-color: #c8d7f0 !important; }}
  tr.zone-DEF:hover td:not(.cell-fix):not([class*="dec-"]):not(.xpts-cell) {{ background-color: #f8d4bc !important; }}
  tr.zone-MID:hover td:not(.cell-fix):not([class*="dec-"]):not(.xpts-cell) {{ background-color: #dedede !important; }}
  tr.zone-FWD:hover td:not(.cell-fix):not([class*="dec-"]):not(.xpts-cell) {{ background-color: #ffe8a3 !important; }}

  tr.zone-border-top td {{ border-top: 3px solid #1f2937 !important; }}
  tr.zone-border-bottom td {{ border-bottom: 3px solid #1f2937 !important; }}

  @keyframes rowHighlightPulse {{
    0%   {{ outline: 3px solid #107c41; filter: brightness(0.92); }}
    100% {{ outline: 3px solid transparent; filter: brightness(1); }}
  }}
  tr.just-placed {{ animation: rowHighlightPulse 1.4s ease-out; }}

  .pos-pills {{ display: inline-flex; gap: 6px; margin-left: 10px; font-size: 11.5px; font-weight: 700; }}
  .pos-pill {{ padding: 2px 7px; border-radius: 4px; border: 1px solid #999; color: #111; }}
  .pos-pill.p-GKP {{ background: #DAE3F3; }}
  .pos-pill.p-DEF {{ background: #FBE5D6; }}
  .pos-pill.p-MID {{ background: #EDEDED; }}
  .pos-pill.p-FWD {{ background: #FFF2CC; }}

  .p-combo-wrap {{ display: flex; align-items: center; gap: 3px; }}
  .p-input {{
    width: 175px; padding: 4px 7px; border: 1px solid #999; border-radius: 4px;
    font-size: 12px; background: rgba(255,255,255,0.88); transition: border-color 0.15s, box-shadow 0.15s;
  }}
  .p-input:focus {{ outline: none; border-color: var(--excel-green); background: #fff; box-shadow: 0 0 0 2px rgba(16,124,65,0.18); }}
  .p-input.invalid-flash {{ border-color: #d32f2f !important; background: #fff2f0 !important; }}
  .p-sel {{ padding: 3px 5px; border: 1px solid #aaa; border-radius: 3px; font-size: 12px; background: rgba(255,255,255,0.88); }}
  .p-gw-in {{ width: 48px; padding: 3px 4px; border: 1px solid #aaa; border-radius: 3px; font-size: 12px; text-align: center; background: rgba(255,255,255,0.88); }}

  #playerDropdownMenu {{
    display: none; position: fixed; z-index: 9999; background: #ffffff;
    border: 1px solid #107c41; border-radius: 5px; box-shadow: 0 6px 18px rgba(0,0,0,0.18);
    max-height: 250px; overflow-y: auto; width: 295px; font-size: 12.5px;
  }}
  .dd-item {{
    padding: 6px 10px; cursor: pointer; display: flex; justify-content: space-between;
    align-items: center; border-bottom: 1px solid #f0f0f0;
  }}
  .dd-item:last-child {{ border-bottom: none; }}
  .dd-item:hover, .dd-item.active {{ background: #e6f4ec; }}
  .dd-meta {{ font-size: 11px; color: #555; font-weight: 600; white-space: nowrap; margin-left: 8px; }}
  .dd-empty {{ padding: 9px 10px; color: #b00020; font-size: 12px; font-weight: 600; text-align: center; }}

  #planerToast {{
    display: none; position: fixed; bottom: 52px; right: 20px; z-index: 10000;
    background: #222; color: #fff; padding: 9px 14px; border-radius: 6px;
    font-size: 12.5px; font-weight: 600; box-shadow: 0 4px 12px rgba(0,0,0,0.25);
  }}

  .cell-fix {{ cursor: pointer; position: relative; transition: opacity 0.15s; }}
  .cell-fix:hover {{ outline: 2px solid #111; z-index: 1; }}
  .cell-inactive {{ opacity: 0.25 !important; text-decoration: line-through; }}
  .cell-bench {{ box-shadow: inset 0 0 0 2px #111; opacity: 0.62; }}
  .badge-mini {{
    display: inline-block; font-size: 9.5px; font-weight: 700; padding: 1px 3px; border-radius: 3px;
    margin-left: 3px; background: rgba(0,0,0,0.75); color: #fff; vertical-align: middle;
  }}
  .cap-badge {{
    display: inline-block; font-size: 10px; font-weight: 700; padding: 1px 4px; border-radius: 3px;
    margin-left: 4px; background: #1e293b; color: #facc15; vertical-align: middle;
  }}
  .dec-now {{ background: #ffd6d6 !important; color: #900 !important; font-weight: 700; text-align: left !important; }}
  .dec-soon {{ background: #fff0c2 !important; color: #7a4f00 !important; font-weight: 700; text-align: left !important; }}
  .dec-plan {{ background: #e8f1ff !important; color: #0b4a99 !important; font-weight: 600; text-align: left !important; }}
  .dec-ok {{ background: #e6f6ec !important; color: #0f5132 !important; font-weight: 600; text-align: left !important; }}
  .dec-hold {{ background: #f3ecff !important; color: #4b1d8c !important; font-weight: 600; text-align: left !important; }}

  .gw-pills {{ display: flex; flex-wrap: wrap; gap: 5px; padding: 9px 12px; background: #f8faf9; border-bottom: 1px solid #e0e0e0; align-items: center; }}
  .gw-pill {{
    padding: 5px 10px; border: 1px solid #bbb; border-radius: 16px; background: white; cursor: pointer;
    font-size: 12px; font-weight: 600; color: #333;
  }}
  .gw-pill.active {{ background: var(--excel-green); color: white; border-color: var(--excel-green); }}
  .lineup-tables-grid {{ display: grid; grid-template-columns: 1.35fr 1fr; gap: 14px; padding: 12px; align-items: start; }}
  @media (max-width: 960px) {{ .lineup-tables-grid {{ grid-template-columns: 1fr; }} }}
  .mini-tbl-box {{ border: 1px solid #d4d4d4; border-radius: 5px; overflow: hidden; background: white; }}
  .mini-tbl-hdr {{
    background: #f3f7f5; padding: 7px 10px; font-size: 13px; font-weight: 700; color: #107c41;
    border-bottom: 1px solid #d4d4d4; display: flex; justify-content: space-between; align-items: center;
  }}
  table.mini-table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; }}
  table.mini-table th {{ background: #e8e8e8; padding: 5px 7px; border: 1px solid #ccc; text-align: center; font-weight: 600; }}
  table.mini-table td {{ padding: 5px 7px; border: 1px solid #e0e0e0; text-align: center; white-space: nowrap; }}
  table.mini-table td.text-left {{ text-align: left; font-weight: 500; }}

  .val-bar {{ display: flex; flex-wrap: wrap; gap: 14px; padding: 9px 12px; background: #f3f6f4; border-top: 1px solid #e0e0e0; font-size: 12.5px; align-items: center; }}
  .val-ok {{ color: #0f5132; font-weight: 700; }}
  .val-err {{ color: #b00020; font-weight: 700; }}
  .val-xpts {{ background: #d6eaf8; color: #0b4a7d; padding: 3px 9px; border-radius: 4px; font-weight: 700; }}
  .val-cap {{ background: #fef3c7; color: #92400e; padding: 3px 9px; border-radius: 4px; font-weight: 700; }}
  .val-rng {{ background: #ede9fe; color: #5b21b6; padding: 3px 9px; border-radius: 4px; font-weight: 700; cursor: help; }}

  .bottom-tabs {{
    background: #e1dfdd; border-top: 1px solid #c8c6c4; display: flex; align-items: center;
    padding: 0 10px; height: 40px; gap: 4px; overflow-x: auto;
  }}
  .sheet-tab {{
    padding: 7px 15px; background: #edebe9; border: 1px solid #c8c6c4; border-bottom: none;
    font-size: 13px; cursor: pointer; color: #333; border-radius: 4px 4px 0 0; white-space: nowrap;
  }}
  .sheet-tab.active {{ background: #ffffff; color: var(--excel-green); font-weight: 700; border-bottom: 3px solid var(--excel-green); }}
  .sub-section {{ padding: 14px 16px 6px; font-weight: 700; color: #107c41; font-size: 14px; background: #f8f9fa; border-top: 2px solid #d4d4d4; }}
  .cmp-chk {{ cursor: pointer; margin-right: 5px; accent-color: var(--excel-green); vertical-align: middle; width: 14px; height: 14px; }}
  tr.cmp-pinned td {{ background-color: #e6f4ec !important; }}
  tr.cmp-pinned td.sticky-col {{ background-color: #d4ecdf !important; }}
  tr.cmp-pinned-last td {{ border-bottom: 3px solid var(--excel-green) !important; }}
  td.cmp-best {{ background-color: #c3ebd0 !important; color: #0b5d30 !important; font-weight: 800 !important; box-shadow: inset 0 0 0 1px #107c41; }}
  .buk-fire {{ background-color: #d4edda !important; color: #0f5132 !important; font-weight: 700; text-align: left !important; }}
  .buk-near {{ background-color: #fff3cd !important; color: #7a4f00 !important; font-weight: 700; text-align: left !important; }}
  .buk-pos {{ background-color: #e3f5e8 !important; color: #0f5132 !important; font-weight: 700; }}
  .buk-neg {{ color: #991b1b; }}
  .buk-odds {{ font-weight: 700; color: #0b4a7d; background-color: #eef6fc !important; }}
  .rep-bar {{
    padding: 9px 12px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    background: #f8faf9; border-bottom: 1px solid #e0e0e0; font-size: 12.5px;
  }}
  .rep-bank-in {{
    width: 62px; padding: 3px 6px; border: 1px solid #aaa; border-radius: 4px;
    font-size: 12.5px; font-weight: 700; text-align: center; background: #fff;
  }}
  .rep-budget-pill {{
    background: #e6f4ec; color: #0f5132; border: 1px solid #a7d7bc;
    padding: 3px 9px; border-radius: 4px; font-weight: 700;
  }}
  .rep-delta-pos {{ color: #0f5132; font-weight: 700; background: #e6f6ec !important; }}
  .rep-delta-neg {{ color: #842029; font-weight: 600; }}
  .rep-diff-save {{ color: #0f5132; font-weight: 600; }}
  .rep-diff-add {{ color: #b45309; font-weight: 600; }}
</style>
</head>
<body>

<div id="fplTooltip"></div>
<div id="playerDropdownMenu" onmousedown="event.preventDefault()"></div>
<div id="planerToast"></div>

<div class="top-bar">
  <div>📊 FPL Plik</div>
  <div class="badge">
    <span>🕒 {updated_at}</span>
    <span>| FDR: {'v2' if FDR_MODEL == 'v2' else 'legacy'} · NPxG: {'= xG' if NPXG_SOURCE == 'xg' else 'wyliczone'}</span>
    <span>| Najbliższa: GW{next_gw_num}</span>
    <span>| Forma L5: {l5_label}<span class="info-icon" data-tip="TOP_L5" onclick="event.stopPropagation(); toggleTip(this)" onmouseenter="showTip(this)" onmouseleave="hideTip()">ⓘ</span></span>
    <span>| Mediana NPxGC/90: {med_npxgc90:.3f}<span class="info-icon" data-tip="TOP_XGC" onclick="event.stopPropagation(); toggleTip(this)" onmouseenter="showTip(this)" onmouseleave="hideTip()">ⓘ</span></span>
    <span>| Mediana PPDA: {med_ppda:.2f}<span class="info-icon" data-tip="TOP_PPDA" onclick="event.stopPropagation(); toggleTip(this)" onmouseenter="showTip(this)" onmouseleave="hideTip()">ⓘ</span></span>
  </div>
</div>

<div class="sheet-container">

  <!-- 1. TABELA PREMIER LEAGUE -->
  <div id="tab-pl" class="tab-view">
    <div class="toolbar">
      <b>🏆 Tabela Premier League</b>
      <span style="margin-left:auto; color:#555;">Najedź na ⓘ, aby zobaczyć objaśnienie · Kliknij nagłówek, aby posortować</span>
    </div>
    <div class="table-scroll"><table class="excel-table" id="tbl-pl"></table></div>
  </div>

  <!-- 2. TABELA PIŁKARZY -->
  <div id="tab-players" class="tab-view">
    <div class="toolbar">
      <div class="toolbar-group"><label>Szukaj:</label><input type="text" id="pSearch" placeholder="Piłkarz..." oninput="renderPlayers()"></div>
      <div class="toolbar-group"><label>Klub:</label><select id="pTeam" onchange="renderPlayers()"><option value="ALL">Wszystkie</option></select></div>
      <div class="toolbar-group"><label>Pozycja:</label>
        <select id="pPos" onchange="renderPlayers()">
          <option value="ALL">Wszystkie</option><option value="GKP">GKP</option><option value="DEF">DEF</option><option value="MID">MID</option><option value="FWD">FWD</option>
        </select>
      </div>
      <div style="margin-left:auto; font-weight:600; color:#107c41;" id="pCount"></div>
    </div>
    <div class="table-scroll"><table class="excel-table" id="tbl-players"></table></div>
  </div>

  <!-- 3. FDR -->
  <div id="tab-fdr" class="tab-view">
    <div class="toolbar">
      <b>Tryb kolorowania kalendarza:</b>
      <button class="mode-btn active" onclick="setFdrMode('fdr_overall', this)">FDR Ogólny <span class="info-icon" data-tip="FDR_ALL" onclick="event.stopPropagation(); toggleTip(this)" onmouseenter="showTip(this)" onmouseleave="hideTip()">ⓘ</span></button>
      <button class="mode-btn" onclick="setFdrMode('fdr_atk', this)">Atak (MID/FWD) <span class="info-icon" data-tip="FDR_ATK" onclick="event.stopPropagation(); toggleTip(this)" onmouseenter="showTip(this)" onmouseleave="hideTip()">ⓘ</span></button>
      <button class="mode-btn" onclick="setFdrMode('fdr_def', this)">Obrona (DEF/GKP) <span class="info-icon" data-tip="FDR_DEF" onclick="event.stopPropagation(); toggleTip(this)" onmouseenter="showTip(this)" onmouseleave="hideTip()">ⓘ</span></button>
      <span style="margin-left:auto; font-size:12px; color:#555;">Reguła: na wyjeździe (A) trudność rywala +1 (maks. 5)</span>
    </div>
    <div class="table-scroll"><table class="excel-table" id="tbl-fdr"></table></div>
  </div>

  <!-- 4. KOKPIT -->
  <div id="tab-kokpit" class="tab-view active">
    <div class="toolbar">
      <div class="toolbar-group"><label>Szukaj:</label><input type="text" id="kSearch" placeholder="Zawodnik / klub..." oninput="renderKokpit()"></div>
      <div class="toolbar-group"><label>Pozycja:</label>
        <select id="kPos" onchange="renderKokpit()">
          <option value="ALL">Wszystkie</option><option value="GKP">GKP</option><option value="DEF">DEF</option><option value="MID">MID</option><option value="FWD">FWD</option>
        </select>
      </div>
      <div class="toolbar-group"><label>Maks. Cena (£):</label>
        <input type="range" id="kPrice" min="3.8" max="{max_price_slider:.1f}" step="0.1" value="{max_price_slider:.1f}" oninput="document.getElementById('kPriceVal').innerText=Number(this.value).toFixed(1); renderKokpit()">
        <span id="kPriceVal" style="font-weight:700; min-width:34px;">{max_price_slider:.1f}</span>
      </div>
      <div class="toolbar-group"><label>Forma L5 ({l5_label}):</label>
        <select id="kTrend" onchange="renderKokpit()">
          <option value="ALL">Wszystkie</option>
          <option value="UP">📈 Rośnie (&ge;+20%)</option>
          <option value="STABLE">➡️ Stabilna</option>
          <option value="DOWN">📉 Spadek (&le;-20%)</option>
          <option value="LOW_MIN">⏸️ Mało min (&lt;90m)</option>
        </select>
      </div>
      <div class="toolbar-group"><label>Status min.:</label>
        <select id="kMinStat" onchange="renderKokpit()">
          <option value="ALL">Wszyscy</option>
          <option value="🟢 Pewniak (>70m)">🟢 Pewniak (&gt;70m)</option>
          <option value="🟡 Rotacja (50-70m)">🟡 Rotacja (50-70m)</option>
          <option value="⚠️ Spadek minut (L5)">⚠️ Spadek minut (L5)</option>
        </select>
      </div>
      <div class="toolbar-group"><label>Scenariusz (GW{next_gw_num}):</label>
        <select id="kScen" onchange="renderKokpit()">
          <option value="ALL">Wszystkie</option>
          <option value="MD">🎁 Samobójczy Pressing (MD)</option>
          <option value="DD">🎪 Chłopcy do bicia (DD)</option>
          <option value="MM">🚧 Elitarny Pressing (MM)</option>
          <option value="DM">🧱 Elitarny Autobus (DM)</option>
        </select>
      </div>
      <div class="toolbar-group">
        <label style="cursor:pointer;"><input type="checkbox" id="kOnlyMine" onchange="renderKokpit()"> Tylko mój skład (👕)</label>
      </div>
      <div class="toolbar-group">
        <label style="cursor:pointer;"><input type="checkbox" id="kHideInj" onchange="renderKokpit()"> Ukryj kontuzjowanych (0%)</label>
      </div>
      <div class="toolbar-group">
        <label style="cursor:pointer;"><input type="checkbox" id="kShowTech" onchange="renderKokpit()"> Pokaż ukryte (składowe xPts, xGC 2-6, Szyfr)</label>
      </div>
      <div class="toolbar-group">
        <button class="mode-btn" id="kCmpOnlyBtn" onclick="toggleCmpOnly()" title="Pokaż wyłącznie zaznaczonych ptaszkiem zawodników">⚖️ Porównaj (0)</button>
        <button class="act-btn danger" id="kCmpClearBtn" onclick="clearCmpPlayers()" style="display:none;" title="Odznacz wszystkich">✕ Wyczyść</button>
      </div>
      <div style="margin-left:auto; font-weight:700; color:#107c41;" id="kCount"></div>
    </div>
    <div class="table-scroll"><table class="excel-table" id="tbl-kokpit"></table></div>
  </div>

  <!-- 5. SKANER WILDCARD I FREE HIT -->
  <div id="tab-scanner" class="tab-view">
    <div class="toolbar">
      <b>💣 Skaner Wildcard (5 GW) i Free Hit</b>
      <div class="toolbar-group" style="margin-left:16px;">
        <label>Zakres kolejek:</label>
        <select id="sScope" onchange="renderScanner()">
          <option value="FUTURE">Od najbliższej (GW{next_gw_num}–GW38)</option>
          <option value="ALL">Cały sezon (GW1–GW38)</option>
        </select>
      </div>
      <span style="margin-left:auto; font-size:12px; color:#555;">Próg Free Hit: {(avg_at_19+std_at_19):.2f} | Próg Wildcard: {(avg_aw_37+std_aw_37):.2f} | Mediana kolejki: {med_at_37:.2f}</span>
    </div>
    <div class="table-scroll">
      <table class="excel-table" id="tbl-scanner"></table>
      <div class="scanner-legend">
        <div class="scanner-legend-title">ℹ️ Jak działa Skaner Wildcard i Free Hit?</div>
        <ul>
          <li><b>Skąd biorą się punkty:</b> w każdej kolejce algorytm liczy siłę ofensywną meczu dla każdego z 20 klubów (<code>NPxG drużyny × NPxGA rywala</code>, skorygowane o grę u siebie/na wyjeździe — pełne liczby widać niżej w Tabeli Chipów). Wynik kolejki to suma <b>5 najlepszych klubów</b>.</li>
          <li><b>Free Hit (1 GW):</b> werdykt <b>💣 WYBUCHOWA</b> zapala się, gdy wynik kolejki przekracza próg statystyczny (średnia + odchylenie standardowe z {half_label_txt} = <b>{(avg_at_19+std_at_19):.2f}</b>) — oznacza wyjątkowo korzystną kolejkę dla faworytów.</li>
          <li><b>Wildcard (5 GW):</b> średnia z 5 kolejnych kolejek (od danej GW włącznie). Werdykt <b>💣 ODPALAJ WILDCARD!</b> pojawia się dopiero, gdy średnia 5-kolejkowa przekracza próg (<b>{(avg_aw_37+std_aw_37):.2f}</b>) <b>oraz</b> minimum 3 z 5 kolejek osiągają co najmniej ligową medianę (<b>{med_at_37:.2f}</b>) — chroni to przed pułapką jednej łatwej kolejki maskującej trudny terminarz.</li>
        </ul>
      </div>
      <div class="sub-section">📋 Podgląd Tabeli Chipów (siła 20 klubów na GW — źródło dla Skanera)</div>
      <table class="excel-table" id="tbl-chips"></table>
    </div>
  </div>

  <!-- 6. PLANER -->
  <div id="tab-planer" class="tab-view">
    <div class="toolbar">
      <b>🗓️ Planer Składu (strefy GKP / DEF / MID / FWD + silnik xPts)</b>
      <div class="toolbar-group">
        <button class="mode-btn active" id="pViewTxt" onclick="setPlanerCellMode('text', this)">Rywale (EVE-H)</button>
        <button class="mode-btn" id="pViewNum" onclick="setPlanerCellMode('num', this)">Trudność (1–5)</button>
        <button class="mode-btn" id="pViewXp" onclick="setPlanerCellMode('xpts', this)">Prognoza (xPts)</button>
      </div>
      <div class="toolbar-group" style="margin-left:auto;">
        <button class="act-btn" onclick="exportPlaner()">💾 Eksportuj JSON</button>
        <button class="act-btn" onclick="importPlaner()">📂 Importuj JSON</button>
        <button class="act-btn danger" onclick="resetPlaner()">↺ Resetuj</button>
      </div>
    </div>
    <div class="table-scroll" id="planerScrollArea">
      <div class="planer-wrap">
        <div class="planer-card">
          <div class="planer-card-hdr">
            <span>📋 TABELA 1: PLANER DŁUGOTERMINOWY (Skład w strefach pozycji + Cele IN)</span>
            <div style="display:flex; gap:6px;">
              <button class="act-btn primary" onclick="addPlanerRow('squad')">+ Dodaj do składu</button>
              <button class="act-btn" onclick="addPlanerRow('targets')">+ Dodaj cel IN</button>
            </div>
          </div>
          <div style="overflow-x:auto;"><table class="excel-table" id="tbl-planer-main"></table></div>
        </div>
<div class="planer-card" id="repCard"></div>
        <div class="planer-card">
          <div class="planer-card-hdr">
            <span>⚽ TABELA 2: PRZYMIARKA SKŁADU NA WYBRANĄ KOLEJKĘ (Wyjściowa 11 i Ławka)</span>
            <div style="display:flex; gap:8px; align-items:center;">
              <button class="act-btn primary" onclick="autoPickBenchForGw()">⚡ Auto-ławka (xPts) <span class="info-icon" data-tip="PLR_AUTO" onclick="event.stopPropagation(); toggleTip(this)" onmouseenter="showTip(this)" onmouseleave="hideTip()">ⓘ</span></button>
              <span id="lineupGwInfo" style="font-weight:600; font-size:12.5px;"></span>
            </div>
          </div>
          <div class="gw-pills" id="planerGwPills"></div>
          <div class="lineup-tables-grid">
            <div class="mini-tbl-box">
              <div class="mini-tbl-hdr"><span>🟢 Wyjściowa 11</span><span id="xiCountBadge"></span></div>
              <table class="mini-table" id="tbl-lineup-xi"></table>
            </div>
            <div class="mini-tbl-box">
              <div class="mini-tbl-hdr"><span>🪑 Ławka rezerwowych</span><span id="benchCountBadge"></span></div>
              <table class="mini-table" id="tbl-lineup-bench"></table>
            </div>
          </div>
          <div class="val-bar" id="lineupValidation"></div>
        </div>
      </div>
    </div>
  </div>

<!-- 7. SKANER BUK -->
  <div id="tab-buk" class="tab-view">
    <div class="toolbar">
      <b>🎯 Skaner BUK (GW{next_gw_num})</b>
      <div class="toolbar-group"><label>Szukaj:</label><input type="text" id="bSearch" placeholder="Zawodnik / klub..." oninput="renderBuk()"></div>
      <div class="toolbar-group"><label>Min. minuty:</label>
        <select id="bMinMins" onchange="renderBuk()">
          <option value="90">&ge; 90 min</option>
          <option value="180">&ge; 180 min</option>
          <option value="270">&ge; 270 min</option>
          <option value="450" selected>&ge; 450 min</option>
        </select>
      </div>
      <div class="toolbar-group"><label style="cursor:pointer;"><input type="checkbox" id="bOnlySetup" checked onchange="renderBuk()"> Tylko 🔥 / ⚡</label></div>
      <div class="toolbar-group"><label style="cursor:pointer;"><input type="checkbox" id="bShowDef" onchange="renderBuk()"> Pokaż też DEF</label></div>
      <div class="toolbar-group"><label style="cursor:pointer;"><input type="checkbox" id="bHideInj" checked onchange="renderBuk()"> Ukryj kontuzjowanych (0%)</label></div>
      <div style="margin-left:auto; font-weight:700; color:#107c41;" id="bCount"></div>
    </div>
    <div class="table-scroll">
      <table class="excel-table" id="tbl-buk"></table>
      <div class="scanner-legend">
        <div class="scanner-legend-title">ℹ️ Jak działa Skaner BUK?</div>
        <ul>
          <li><b>Niedobór/90 (<code>xG/90 − G/90</code>):</b> pokazuje realną niedoskuteczność na 90 minut (działa także dla graczy z już zdobytymi bramkami). Obok widać <b>Niedobór (sez.)</b> = <code>xG − G</code> dla kontekstu próbki.</li>
          <li><b>🔥 KANDYDAT NA GOLA:</b> Niedobór/90 &ge; <b>0.25</b> oraz oba warunki rywala (dla 1. meczu kolejki): <b>xGC Rywala &gt; {mean_xgc90:.3f}</b> (średnia ligowa ważona meczami) i <b>PPDA Rywala &lt; {med_ppda:.2f}</b> (wysoki pressing = miejsce na kontry).</li>
          <li><b>⚡ BLISKI GOLA:</b> Niedobór/90 &ge; <b>0.15</b> oraz spełniony przynajmniej jeden warunek rywala (xGC &gt; średnia ligowa lub PPDA &lt; mediana).</li>
          <li><b>Szansa na gola i Kurs fair:</b> wyliczane dla 1. meczu kolejki z silnika xPts (rozkład Poissona: <code>1 − e<sup>−λ</sup></code>, z uwzględnieniem dwumodalnego xMins, wygaszania EWMA, rzutów karnych, H/A i xGA rywala). Jeśli u bukmachera kurs na gola jest wyższy niż <b>Kurs fair</b>, typ ma matematyczne value.</li>
        </ul>
      </div>
    </div>
  </div>

</div>

<div class="bottom-tabs">
  <div class="sheet-tab" onclick="switchTab('pl', this)">1. 🏆 Tabela Premier League</div>
  <div class="sheet-tab" onclick="switchTab('players', this)">2. 👤 Tabela Piłkarzy</div>
  <div class="sheet-tab" onclick="switchTab('fdr', this)">3. 📅 FDR</div>
  <div class="sheet-tab active" onclick="switchTab('kokpit', this)">4. 🎛️ Kokpit</div>
  <div class="sheet-tab" onclick="switchTab('scanner', this)">5. 💣 Skaner Wildcard i Free Hit</div>
  <div class="sheet-tab" onclick="switchTab('planer', this)">6. 🗓️ Planer</div>
  <div class="sheet-tab" onclick="switchTab('buk', this)">7. 🎯 Skaner BUK</div>
</div>

<script>
const dataPL = {json_pl};
const dataPlayers = {json_players};
const dataCatalog = {json_catalog};
const dataFDR = {json_fdr};
const teamFixShort = {json_team_fix_short};
const gwMeta = {json_gw_meta};
const dataKokpit = {json_kokpit};
const dataBuk = {json_buk};
const medXgc = {mean_xgc90:.3f};
const medPpda = {med_ppda:.2f};
const GW_DECAY = {GW_DECAY};
const FT_VALUE = {FT_VALUE};
const HIT_COST = {HIT_COST};
const planerXptsMap = {json_planer_xpts};
const radarCuts = {json_radar_cuts};
const rollingGWs = {json_rolling_gws};
const planerGWs = {json_planer_gws};
const dataScanner = {json_scanner};
const dataChips = {json_chip_matrix};
const nextGwNum = {next_gw_num};
const defaultSquad = {json_def_squad};
const defaultTargets = {json_def_targets};

// ============================================================================
// SYSTEM DYMKÓW (TOOLTIPÓW) ⓘ ORAZ PARAGONÓW xPts
// ============================================================================
const TIPS = {{
  TOP_L5: {{
    title: 'Okno formy (L5)',
    body: 'Ostatnie 5 zakończonych kolejek do podglądu trendu minut i xGI. Silnik xPts wygładza wszystkie rozegrane mecze ciągłą wagą czasową <b>EWMA</b> (czas połowicznego zaniku = <b>6 meczów</b>) stabilizowaną priorem pozycyjnym oraz uwzględnia powroty starterów w xMins.'
  }},
  TOP_XGC: {{
    title: 'Ligowa mediana NPxGC/90',
    body: 'Środkowa wartość oczekiwanych bramek traconych bez rzutów karnych na mecz w Premier League — punkt odniesienia dla silnika xPts, FDR i Scenariuszy.'
  }},
  TOP_PPDA: {{
    title: 'Ligowa mediana PPDA',
    body: 'Środkowa wartość intensywności pressingu w lidze — oddziela drużyny pressujące wysoko od broniących głębiej.'
  }},

  // Zakładka 1: Tabela Premier League
  PL_XG: {{ title: 'xG (Expected Goals)', body: 'Oczekiwane bramki zdobyte. Suma jakości wszystkich oddanych strzałów drużyny.' }},
  PL_NPXG: {{ title: 'NPxG (Non-Penalty xG)', body: '{npxg_tip_body}' }},
  PL_XGA: {{ title: 'xGA (Expected Goals Against)', body: 'Oczekiwane bramki stracone — im niższa wartość, tym szczelniejsza defensywa.' }},
  PL_NPXGA: {{ title: 'NPxGA (Non-Penalty xGA)', body: '{npxga_tip_body}' }},
  PL_PPDA: {{ title: 'PPDA (Intensywność pressingu)', body: 'Liczba podań, na jakie zespół pozwala rywalowi na jego połowie, zanim spróbuje odebrać piłkę. <b>Im niższa wartość, tym agresywniejszy pressing.</b><span class="tip-muted">Aktualizowane na żywo z PitchAPI.</span>' }},
  PL_OPPDA: {{ title: 'OPPDA (Odporność na pressing)', body: 'Średnia liczba podań, jaką drużyna wymienia na własnej połowie przed atakiem rywala. <b>Im wyższa wartość</b>, tym łatwiej zespół rozgrywa piłkę.' }},
  PL_TAKT: {{ title: 'Taktyczne xGC90', body: '{takt_tip_body}' }},
  PL_XGD: {{ title: 'xGD (Różnica xG na mecz)', body: 'Średnia różnica oczekiwanych bramek na mecz: <b>(NPxG − NPxGA) / mecze</b>. Pokazuje realną siłę netto drużyny.' }},
  PL_FDR: {{ title: 'FDR (Wskaźnik trudności rywala)', body: '{fdr_tip_pl}' }},

  // Zakładka 2: Tabela Piłkarzy
  P_STATUS: {{ title: 'Status dostępności (FPL API)', body: 'Aktualna flaga zdrowia/zawieszenia z oficjalnego FPL API: 🟢 100%, 🟡 75%, 🟠 50%/25%, 🔴 0%. Najedź na kropkę, aby przeczytać komunikat.' }},
  P_XGCHAIN: {{ title: 'xGChain', body: 'Wskaźnik podglądowy udziału w akcjach bramkowych.<span class="tip-muted">Tymczasowo pokazuje oficjalne xGI z FPL (xG + xA) do powrotu Understatu.</span>' }},
  P_DEFCON: {{ title: 'DefCon (Defensive Contributions)', body: 'Akcje defensywne punktowane w FPL (+2 pkt za mecz): dla <b>DEF</b> próg to <b>≥10</b> (wybicia, bloki, przechwyty, odbiory), a dla <b>MID/FWD</b> próg to <b>≥12</b> (wraz z odzyskaniami piłki).' }},
  P_SAVES: {{ title: 'Obrony (Saves)', body: 'Łączna liczba interwencji bramkarza w sezonie (+1 pkt w FPL za każde 3 obrony w meczu).' }},
  P_BONUS: {{ title: 'Bonus i BPS/90', body: 'Punkty bonusowe (1–3 pkt dla top 3 zawodników meczu wg systemu BPS) oraz średnia liczba punktów BPS na 90 minut.' }},

  // Zakładka 3: FDR
  FDR_ALL: {{ title: 'FDR Ogólny', body: '{fdr_tip_all}' }},
  FDR_ATK: {{ title: 'Trudność dla Ataku (MID / FWD)', body: '{fdr_tip_atk}' }},
  FDR_DEF: {{ title: 'Trudność dla Obrony (DEF / GKP)', body: '{fdr_tip_def}' }},

  // Zakładka 4: Kokpit
  K_XMINS: {{ title: 'xMins (Przewidywane minuty)', body: 'Oczekiwana liczba minut na mecz (miks sezonu i L5 z ochroną pewniaków wracających po krótkiej pauzie). Wyznacza szanse na 1 pkt za grę, 2 pkt za ≥60 min oraz skaluje statystyki.' }},
  K_XGI90: {{ title: 'xGI90 (Sezon)', body: 'Oczekiwany udział przy golach (<b>xG + xA</b>) na 90 minut za cały sezon.' }},
  K_DEFCON90: {{ title: 'DefCon/90', body: 'Średnia akcji defensywnych na 90 minut. Zielone podświetlenie oznacza graczy regularnie dobijających do progu <b>+2 pkt</b> (<b>≥10</b> dla DEF, <b>≥12</b> dla MID/FWD).' }},
  K_MIN_L5: {{ title: 'Min L5 (Minuty z 5 GW)', body: 'Suma minut z ostatnich 5 kolejek (maks. 450). Żółte tło (<b>&lt; 175 min</b>) ostrzega przed rotacją lub urazem.' }},
  K_XG_L5: {{ title: 'xG L5 (Forma strzelecka)', body: 'Suma oczekiwanych bramek (xG) z ostatnich 5 kolejek.' }},
  K_XGI90_L5: {{ title: 'xGI90 L5 (Trend formy)', body: 'Aktualna forma ofensywna na 90 minut z L5 w porównaniu z sezonem: 📈 zwyżka (≥+20%), ➡️ stabilna, 📉 spadek (≤−20%), ⏸️ za mało minut (&lt;90m).' }},
  K_XGC_TEAM: {{ title: 'xGC/90 Drużyny', body: 'Średnie oczekiwane bramki tracone przez całą drużynę na mecz. Im niżej, tym szczelniejsza defensywa.' }},
  K_W1: {{ title: 'Werdykt (Atak)', body: 'Ocena czysto ofensywna na bazie xGI90 (pomaga wyłapać również ofensywnych obrońców).' }},
  K_OBR: {{ title: 'Ocena obrony', body: '🛡️ Mur przy xGC/90 ≤ 1.30, powyżej ⚠️ Dziurawi.' }},
  K_CS: {{ title: 'Szansa na CS (Poisson)', body: 'Prawdopodobieństwo czystego konta drużyny z iloczynowego rozkładu Poissona: (xGA/90 klubu × xG/90 rywala ÷ średnia ligowa) z korektą dom/wyjazd (×0.90 / ×1.10); dla zawodnika dodatkowo skalowane czasem ekspozycji >60 min i szansą występu.' }},
  K_XPTS_GW: {{ title: 'xPts GW (Pełna prognoza na najbliższą kolejkę)', body: 'Kompletna prognoza punktów FPL obejmująca <b>9 składników</b>: Występ (dwumodalne xMins START/SUB + flaga kontuzji), Gole (z karnymi), Asysty, CS (także +1 dla MID), kary za 2+ stracone gole, <b>DefCon</b> (rozkład ujemny dwumianowy), <b>Obrony</b> (GKP), <b>Bonus</b> i Kartki.<span class="tip-muted">Najedź na dowolną liczbę w tej kolumnie, aby zobaczyć pełny paragon punktowy!</span>' }},
  K_W2: {{ title: 'Werdykt (Poz)', body: 'Szybka ocena dopasowana do pozycji: dla DEF/GKP patrzy na obronę zespołu, dla MID/FWD na xGI90.' }},
  K_EO: {{ title: 'Status EO (Posiadanie)', body: '🗡️ Super Diff (poniżej 10% posiadania) vs 🛡️ Szablon (od 10% w górę).' }},
  K_GC_OPP: {{ title: 'GC Rywala (H/A)', body: 'Oczekiwane bramki tracone na mecz przez najbliższego rywala, <b>już skorygowane o boisko</b> (×1.10 u siebie, ×0.90 na wyjeździe).' }},
  K_XPTS_6GW: {{ title: 'xPts 6GW (Zdyskontowana suma za 6 kolejek)', body: 'Zdyskontowana czasowo (<b>×0.88</b> na kolejkę w przód) suma przewidywanych punktów FPL w najbliższych 6 kolejkach (uwzględnia DGW, BLANKI, kartki oraz daty powrotu po kontuzjach z FPL API).<span class="tip-muted">Najedź na liczbę, aby zobaczyć rozbicie po każdej kolejce!</span>' }},
  K_XPTS_VAL: {{ title: 'xPts/£ (Wartość za milion)', body: 'Stosunek <b>xPts 6GW ÷ Cena</b>. Pozwala błyskawicznie znaleźć najlepsze tanie opcje (np. obrońców za £4.5m z wysokim DefCon).' }},
  K_RADAR: {{ title: 'Radar (Dynamiczne progi)', body: 'Klasyfikacja oparta na realnym rozkładzie <b>xPts 6GW</b> osobno w ramach każdej pozycji: top 20% = 🛒 Priorytet Kupna, środek = ✅ Dobra Opcja, dół 35% = ❌ Pozbądź się.' }},
  K_SCEN: {{ title: 'Przewidywany Scenariusz (GW+1)', body: 'Podglądowy profil taktyczny najbliższego rywala na podstawie jego pressingu (PPDA) i szczelności obrony (xGA/90) względem mediany ligi. Nie nakłada już podwójnego mnożnika na xPts, bo siła defensywy rywala jest bezpośrednio uwzględniona w silniku.' }},

  // Zakładka 5: Skaner
  S_FH_SC: {{ title: 'Skaner Free Hit (Wynik 1 GW)', body: 'Suma siły ofensywnej 5 najlepszych klubów w tej kolejce (z Tabeli Chipów niżej).' }},
  S_FH_VR: {{ title: 'Werdykt Free Hit', body: '💣 WYBUCHOWA zapala się powyżej progu statystycznego (średnia + odchylenie standardowe).' }},
  S_WC_SC: {{ title: 'Skaner Wildcard (Średnia 5 GW)', body: 'Średni wynik z 5 kolejnych kolejek (od tej kolejki włącznie).' }},
  S_WC_VR: {{ title: 'Werdykt Wildcard', body: '💣 ODPALAJ WILDCARD! wymaga średniej 5 GW powyżej progu oraz min. 3 z 5 kolejek ≥ mediana ligi.' }},

  // Zakładka 6: Planer
  PLR_STATUS: {{ title: 'Status gracza w Planerze', body: '💎 Premium (bez alarmu sprzedaży), 🪵 Słup (tani rezerwowy, priorytet na ławkę w Auto-ławce), ♻️ Rotacja (oceniany pod kątem terminarza).' }},
  PLR_DEC: {{ title: 'Decyzja (Alarm xPts i kontuzji)', body: 'Sprawdza dostępność (0%) oraz <b>zdyskontowaną sumę xPts</b> (×0.88/GW) w oknie <b>4 kolejnych kolejek</b>. Próg alarmowy skaluje się dynamicznie ceną gracza i długością okna (od ~<b>7.7–12.0 pkt</b> dla GKP/DEF oraz ~<b>8.7–14.6 pkt</b> dla MID/FWD).' }},
  PLR_OUTIN: {{ title: 'Kolumna OUT / IN', body: 'Wpisz numer kolejki sprzedaży (OUT) lub zakupu (IN). Kliknięcie kafelka meczu sadza gracza na ławce (Ł).' }},
  PLR_AUTO: {{ title: '⚡ Auto-ławka (po xPts)', body: 'Automatycznie wybiera optymalną wyjściową 11 na wybraną kolejkę pod <b>najwyższą sumę xPts</b> (z zachowaniem legalnej formacji FPL, sadzając najpierw graczy ze statusem 🪵 Słup i kontuzjowanych 0%).' }},

  // Zakładka 7: Skaner BUK
  B_DEF90: {{ title: 'Niedobór/90 (xG/90 − G/90)', body: 'Różnica między oczekiwanym a faktycznym tempem strzelania bramek na 90 min. Dodatnia wartość oznacza, że zawodnik marnuje sytuacje i statystycznie „wisi mu gol”.' }},
  B_DEFTOT: {{ title: 'Niedobór (sezon: xG − G)', body: 'Łączna różnica między sezonowym xG a zdobytymi golami. Pozwala odróżnić duży niedobór po wielu meczach od małej próbki.' }},
  B_XGC: {{ title: 'xGC Rywala (H/A)', body: 'Oczekiwane bramki tracone przez 1. rywala w kolejce (z korektą H/A). Zielone podświetlenie oznacza wartość <b>powyżej średniej ligowej</b> ważonej meczami.' }},
  B_PPDA: {{ title: 'PPDA Rywala', body: 'Intensywność pressingu 1. rywala w kolejce. Zielone podświetlenie oznacza wartość <b>poniżej ligowej mediany</b> (wysoki pressing = otwarta gra i miejsce na kontry).' }},
  B_PGOAL: {{ title: 'Szansa na gola (Poisson)', body: 'Prawdopodobieństwo zdobycia min. 1 gola w 1. meczu kolejki z silnika xPts: <b>1 − e<sup>−λ</sup></b> (uwzględnia dwumodalne xMins, EWMA, rzuty karne, H/A i xGA rywala).' }},
  B_ODDS: {{ title: 'Kurs fair (1 / P)', body: 'Uczciwy kurs bukmacherski wynikający z naszego modelu. Jeśli u bukmachera wisi <b>wyższy kurs</b> niż tutaj, typ ma matematyczne value.' }},
  B_SETUP: {{ title: 'Setup BUK', body: '<b>🔥 KANDYDAT NA GOLA:</b> Niedobór/90 ≥ 0.25 + oba warunki 1. rywala (xGC &gt; średnia ligowa i PPDA &lt; mediana).<br><b>⚡ BLISKI GOLA:</b> Niedobór/90 ≥ 0.15 + min. jeden warunek rywala.' }}
}};

let pinnedTipEl = null;

function escHtml(s) {{
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}}

function tipIcon(key) {{
  if (!key || !TIPS[key]) return '';
  return `<span class="info-icon" data-tip="${{key}}" onclick="event.stopPropagation(); toggleTip(this)" onmouseenter="showTip(this)" onmouseleave="hideTip()">ⓘ</span>`;
}}

function positionTooltip(anchorEl) {{
  const box = document.getElementById('fplTooltip');
  const rect = anchorEl.getBoundingClientRect();
  box.style.visibility = 'hidden';
  box.style.display = 'block';
  const bw = box.offsetWidth;
  const bh = box.offsetHeight;
  const pad = 10;

  let left = rect.left + rect.width / 2 - bw / 2;
  if (left < pad) left = pad;
  if (left + bw > window.innerWidth - pad) left = window.innerWidth - bw - pad;

  let top = rect.bottom + 8;
  if (top + bh > window.innerHeight - pad) {{
    top = rect.top - bh - 8;
    if (top < pad) top = pad;
  }}

  box.style.left = left + 'px';
  box.style.top = top + 'px';
  box.style.visibility = 'visible';
}}

function showHtmlTip(anchorEl, html) {{
  const box = document.getElementById('fplTooltip');
  box.innerHTML = html;
  positionTooltip(anchorEl);
}}

function showTip(anchorEl) {{
  const key = anchorEl.getAttribute('data-tip');
  const data = TIPS[key];
  if (!data) return;
  showHtmlTip(anchorEl, `<div class="tip-title">${{data.title}}</div><div>${{data.body}}</div>`);
}}

function hideTip(force) {{
  if (!force && pinnedTipEl) return;
  pinnedTipEl = null;
  document.getElementById('fplTooltip').style.display = 'none';
}}

function toggleTip(anchorEl) {{
  if (pinnedTipEl === anchorEl) {{ hideTip(true); }}
  else {{ pinnedTipEl = anchorEl; showTip(anchorEl); }}
}}

function toggleHtmlTip(anchorEl, html) {{
  if (pinnedTipEl === anchorEl) {{ hideTip(true); }}
  else {{ pinnedTipEl = anchorEl; showHtmlTip(anchorEl, html); }}
}}

function showInlineTip(anchorEl) {{
  const raw = anchorEl.getAttribute('data-tip-html');
  if (raw) showHtmlTip(anchorEl, decodeURIComponent(raw));
}}

function toggleInlineTip(anchorEl) {{
  const raw = anchorEl.getAttribute('data-tip-html');
  if (raw) toggleHtmlTip(anchorEl, decodeURIComponent(raw));
}}

document.addEventListener('click', (e) => {{
  if (pinnedTipEl && !e.target.closest('.info-icon,.xpts-cell,.st-dot,.tag-icon')) hideTip(true);
}});
window.addEventListener('resize', () => hideTip(true));
document.addEventListener('scroll', () => hideTip(true), true);

function statusDotHtml(status, chance, news) {{
  let cls = 'st-ok', lbl = 'Dostępny (100%)';
  if (status === 'u') {{ cls = 'st-0'; lbl = 'Niedostępny (poza kadrą)'; }}
  else if (chance === 0) {{ cls = 'st-0'; lbl = 'Niedostępny / Kontuzja / Zawieszenie (0%)'; }}
  else if (chance <= 50) {{ cls = 'st-50'; lbl = `Wątpliwy występ (${{chance}}%)`; }}
  else if (chance < 100) {{ cls = 'st-75'; lbl = `Lekki znak zapytania (${{chance}}%)`; }}
  const body = news ? `${{escHtml(lbl)}}<span class="tip-muted">${{escHtml(news)}}</span>` : escHtml(lbl);
  const html = encodeURIComponent(`<div class="tip-title">Status FPL</div><div>${{body}}</div>`);
  return `<span class="st-dot ${{cls}}" data-tip-html="${{html}}" onclick="event.stopPropagation(); toggleInlineTip(this)" onmouseenter="showInlineTip(this)" onmouseleave="hideTip()"></span>`;
}}

function calcSingleRange(mu, sd) {{
  if (mu <= 0.05 || sd <= 0.05) return {{ lo: Math.max(0, mu), hi: Math.max(0, mu) }};
  return {{
    lo: Math.max(0, mu - 0.75 * sd),
    hi: mu + 0.85 * sd
  }};
}}

function calcTeamRange(mu, sd) {{
  if (mu <= 0.5 || sd <= 0.05) return {{ lo: Math.max(0, mu), hi: Math.max(0, mu) }};
  const cv2 = Math.pow(sd / mu, 2);
  const sig = Math.sqrt(Math.log(1 + cv2));
  const muLn = Math.log(mu) - 0.5 * sig * sig;
  const z = 0.84162;
  return {{
    lo: Math.max(0, Math.exp(muLn - z * sig)),
    hi: Math.max(mu, Math.exp(muLn + z * sig))
  }};
}}

function buildXptsReceiptHtml(brk, title, total, extraNote, sdVal) {{
  const labels = [
    ['Występ (xMins)', brk[0]],
    ['Gole (xG)', brk[1]],
    ['Asysty (xA)', brk[2]],
    ['Czyste konto (CS)', brk[3]],
    ['Stracone gole (−1/2g)', brk[4]],
    ['DefCon (+2 pkt)', brk[5]],
    ['Obrony (+1/3 obr.)', brk[6]],
    ['Bonus (BPS)', brk[7]],
    ['Kartki (ŻK / CzK)', brk[8]],
  ];
  let rows = '';
  labels.forEach(([lbl, val]) => {{
    if (Math.abs(val) < 0.005) return;
    const vCls = val > 0 ? 'tip-pos' : 'tip-neg';
    const sign = val > 0 ? '+' : '';
    rows += `<div>${{lbl}}</div><div class="tip-val ${{vCls}}">${{sign}}${{val.toFixed(2)}}</div>`;
  }});
  if (!rows) rows = `<div>Brak punktów (BLANK / 0% szans)</div><div class="tip-val">0.00</div>`;
  let rangeHtml = '';
  if (sdVal && sdVal > 0.05 && total > 0.05) {{
    const rng = calcSingleRange(Number(total), Number(sdVal));
    rangeHtml = `<div style="margin-top:4px; font-size:11.5px; color:#cbd5e1; display:flex; justify-content:space-between; gap:10px;"><span>📉 Podłoga / 📈 Sufit (P20–P80):</span><b style="color:#fde68a;">${{rng.lo.toFixed(1)}} – ${{rng.hi.toFixed(1)}} pkt</b></div><div style="font-size:11px; color:#94a3b8; text-align:right;">Odchylenie std (σ): ±${{Number(sdVal).toFixed(2)}} pkt</div>`;
  }}
  const noteHtml = extraNote ? `<span class="tip-muted">${{escHtml(extraNote)}}</span>` : '';
  return `<div class="tip-title">${{escHtml(title)}}</div><div class="tip-grid">${{rows}}</div><div class="tip-total"><span>Razem xPts</span><span>${{Number(total).toFixed(2)}} pkt</span></div>${{rangeHtml}}${{noteHtml}}`;
}}

function buildXpts6Html(list, playerName, total) {{
  let rows = '';
  let rawSum = 0;
  (list || []).forEach(it => {{
    const v = Number(it.xp);
    rawSum += v;
    rows += `<div>${{escHtml(it.gw)}} (${{escHtml(it.fx)}})</div><div class="tip-val tip-pos">${{v.toFixed(2)}}</div>`;
  }});
  return `<div class="tip-title">${{escHtml(playerName)}} — 6 kolejek</div><div class="tip-grid">${{rows}}</div><div class="tip-total"><span>Suma 6 GW (zdyskont.)</span><span>${{Number(total).toFixed(2)}} pkt</span></div><span class="tip-muted">Surowa suma bez dyskonta (×0.88/GW): ${{rawSum.toFixed(2)}} pkt</span>`;
}}

function xptsTierClass(v) {{
  if (v <= 0.05) return 'xp-tier-0';
  if (v >= 5.5) return 'xp-tier-5';
  if (v >= 4.0) return 'xp-tier-4';
  if (v >= 2.7) return 'xp-tier-3';
  return 'xp-tier-2';
}}
let plSort = {{ col: 'points', asc: false }};
let pSort = {{ col: 'G', asc: false }};
let kSort = {{ col: 'xPts_6GW', asc: false }};
let bSort = {{ col: 'Setup_Rank', asc: false }};
let cmpPlayers = new Set();
let cmpOnlyMode = false;
let fdrMode = 'fdr_overall';
let planerCellMode = 'text';
let selectedLineupGw = planerGWs[0] || nextGwNum;
let lastPlacedPlayer = null;

const POS_RANK = {{ GKP: 1, DEF: 2, MID: 3, FWD: 4 }};
const STORAGE_KEY = 'fpl_v7_planer_state_v3';

function normStr(s) {{
  return (s || '')
    .toLowerCase()
    .replace(/ß/g, 'ss')
    .replace(/ø/g, 'o')
    .replace(/ł/g, 'l')
    .replace(/đ/g, 'd')
    .replace(/ð/g, 'd')
    .replace(/ı/g, 'i')
    .replace(/æ/g, 'ae')
    .replace(/œ/g, 'oe')
    .replace(/þ/g, 'th')
    .normalize('NFD')
    .replace(/[\\u0300-\\u036f]/g, '')
    .trim();
}}

function findExactPlayer(name) {{
  if (!name || !name.trim()) return null;
  const q = normStr(name);
  const qAlt = q.replace(/dj/g, 'd');
  return dataCatalog.find(p => {{
    const np = normStr(p.player);
    return np === q || np === qAlt;
  }}) || null;
}}

function migrateSavedNames(stateObj) {{
  let changed = false;
  ['squad', 'targets'].forEach(sec => {{
    (stateObj[sec] || []).forEach(r => {{
      if (r.player) {{
        const match = findExactPlayer(r.player);
        if (match && match.player !== r.player) {{
          r.player = match.player;
          changed = true;
        }}
      }}
    }});
  }});
  return changed;
}}

let planerState = loadPlanerState();

function loadPlanerState() {{
  try {{
    const raw = localStorage.getItem(STORAGE_KEY) || localStorage.getItem('fpl_v7_planer_state_v2') || localStorage.getItem('fpl_v7_planer_state_v1');
    if (raw) {{
      const parsed = JSON.parse(raw);
      if (parsed && Array.isArray(parsed.squad) && Array.isArray(parsed.targets)) {{
        parsed.benchMap = parsed.benchMap || {{}};
        if (migrateSavedNames(parsed)) {{
          try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(parsed)); }} catch (e) {{}}
        }}
        return parsed;
      }}
    }}
  }} catch (e) {{}}
  return {{
    squad: JSON.parse(JSON.stringify(defaultSquad)),
    targets: JSON.parse(JSON.stringify(defaultTargets)),
    benchMap: {{}}
  }};
}}

function savePlanerState() {{
  try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(planerState)); }} catch (e) {{}}
}}

function getMySquadSet() {{
  const s = new Set();
  (planerState.squad || []).forEach(r => {{
    if (r.player) s.add(r.player);
  }});
  return s;
}}

function getMyTargetsSet() {{
  const s = new Set();
  (planerState.targets || []).forEach(r => {{
    if (r.player) s.add(r.player);
  }});
  return s;
}}

function addTargetFromKokpit(playerName) {{
  if (!playerName) return;
  const inSquad = getMySquadSet().has(playerName);
  if (inSquad) {{
    showToast(`👕 ${{playerName}} jest już w Twoim składzie w Planerze.`);
    return;
  }}
  const already = (planerState.targets || []).some(r => r.player === playerName);
  if (already) {{
    showToast(`🎯 ${{playerName}} jest już na liście celów IN w Planerze.`);
    return;
  }}
  planerState.targets.push({{ player: playerName, status: '', inGw: String(nextGwNum) }});
  savePlanerState();
  renderPlaner();
  renderKokpit();
  showToast(`🎯 Dodano ${{playerName}} do Celów IN w Planerze (GW${{nextGwNum}}).`);
}}

let toastTimer = null;
function showToast(msg) {{
  const el = document.getElementById('planerToast');
  el.innerText = msg;
  el.style.display = 'block';
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {{ el.style.display = 'none'; }}, 2800);
}}

function switchTab(id, el) {{
  closePlayerDropdown();
  hideTip(true);
  document.querySelectorAll('.tab-view').forEach(v => v.classList.remove('active'));
  document.querySelectorAll('.sheet-tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  el.classList.add('active');
}}

function cmpVal(a, b, asc) {{
  if (typeof a === 'string' && typeof b === 'string') return asc ? a.localeCompare(b) : b.localeCompare(a);
  return asc ? (a - b) : (b - a);
}}

// ============================================================================
// 1. TABELA PREMIER LEAGUE
// ============================================================================
const PL_TIP_MAP = {{
  'xG': 'PL_XG', 'NPxG': 'PL_NPXG', 'xGA': 'PL_XGA', 'NPxGA': 'PL_NPXGA',
  'PPDA': 'PL_PPDA', 'OPPDA': 'PL_OPPDA', 'Taktyczne xGC90': 'PL_TAKT',
  'xGD': 'PL_XGD', 'FDR': 'PL_FDR'
}};

function renderPL() {{
  const cols = Object.keys(dataPL[0] || {{}});
  const rows = [...dataPL].sort((a, b) => cmpVal(a[plSort.col], b[plSort.col], plSort.asc));
  let html = '<thead><tr><th>#</th>' + cols.map(c =>
    `<th onclick="sortPL('${{c}}')">${{c}}${{tipIcon(PL_TIP_MAP[c])}} ${{plSort.col===c ? (plSort.asc?'▲':'▼') : ''}}</th>`
  ).join('') + '</tr></thead><tbody>';
  rows.forEach((r, idx) => {{
    html += `<tr><td class="text-center">${{idx+1}}</td>`;
    cols.forEach(c => {{
      let cls = '';
      if (c === 'team') cls = 'text-left';
      else if (c === 'Skrót') cls = 'text-center';
      else if (c === 'FDR') cls = 'fdr-' + r[c];
      html += `<td class="${{cls}}">${{escHtml(r[c])}}</td>`;
    }});
    html += '</tr>';
  }});
  document.getElementById('tbl-pl').innerHTML = html + '</tbody>';
}}
function sortPL(c) {{ plSort = {{ col: c, asc: plSort.col === c ? !plSort.asc : false }}; renderPL(); }}

// ============================================================================
// 2. TABELA PIŁKARZY (Status, DefCon, Obrony, Bonus, BPS/90, ŻK)
// ============================================================================
function initPlayersFilter() {{
  const teams = [...new Set(dataPlayers.map(p => p.team))].sort();
  const sel = document.getElementById('pTeam');
  teams.forEach(t => {{ const o = document.createElement('option'); o.value = t; o.textContent = t; sel.appendChild(o); }});
}}

function renderPlayers() {{
  const q = normStr(document.getElementById('pSearch').value);
  const qAlt = q.replace(/dj/g, 'd');
  const team = document.getElementById('pTeam').value;
  const pos = document.getElementById('pPos').value;
  let rows = dataPlayers.filter(r => {{
    if (q) {{
      const np = normStr(r.player);
      const nt = normStr(r.team);
      if (!np.includes(q) && !np.includes(qAlt) && !nt.includes(q)) return false;
    }}
    if (team !== 'ALL' && r.team !== team) return false;
    if (pos !== 'ALL' && r.Pozycja !== pos) return false;
    return true;
  }});
  rows.sort((a, b) => cmpVal(a[pSort.col], b[pSort.col], pSort.asc));
  document.getElementById('pCount').innerText = `Piłkarze: ${{rows.length}} / ${{dataPlayers.length}}`;

  const cols = [
    {{ k: 'player', lbl: 'Piłkarz', cls: 'text-left sticky-col' }},
    {{ k: 'team', lbl: 'Klub', cls: 'text-left' }},
    {{ k: 'Pozycja', lbl: 'Poz', cls: 'text-center' }},
    {{ k: 'Cena', lbl: 'Cena', fmt: v => Number(v).toFixed(1) }},
    {{ k: 'chance', lbl: 'Status', cls: 'text-center', isStatus: true, tip: 'P_STATUS' }},
    {{ k: 'apps', lbl: 'Starty' }},
    {{ k: 'min', lbl: 'Min' }},
    {{ k: 'G', lbl: 'G' }},
    {{ k: 'A', lbl: 'A' }},
    {{ k: 'xG', lbl: 'xG' }},
    {{ k: 'NPxG', lbl: 'NPxG' }},
    {{ k: 'xA', lbl: 'xA' }},
    {{ k: 'xGChain', lbl: 'xGChain', tip: 'P_XGCHAIN' }},
    {{ k: 'xG90', lbl: 'xG90' }},
    {{ k: 'xA90', lbl: 'xA90' }},
    {{ k: 'DefCon', lbl: 'DefCon', tip: 'P_DEFCON' }},
    {{ k: 'DefCon90', lbl: 'DefCon/90', tip: 'P_DEFCON', isDC: true }},
    {{ k: 'Obrony', lbl: 'Obrony', tip: 'P_SAVES' }},
    {{ k: 'Bonus', lbl: 'Bonus', tip: 'P_BONUS' }},
    {{ k: 'BPS90', lbl: 'BPS/90', tip: 'P_BONUS' }},
    {{ k: 'ZK', lbl: 'ŻK' }},
    {{ k: 'Posiadanie', lbl: 'Posiadanie', fmt: v => (Number(v) * 100).toFixed(1) + '%' }}
  ];

  let html = '<thead><tr><th>#</th>' + cols.map(c => {{
    const sticky = c.k === 'player' ? 'sticky-col' : '';
    return `<th class="${{sticky}}" onclick="sortPlayers('${{c.k}}')">${{c.lbl}}${{tipIcon(c.tip)}} ${{pSort.col===c.k ? (pSort.asc?'▲':'▼') : ''}}</th>`;
  }}).join('') + '</tr></thead><tbody>';

  rows.forEach((r, idx) => {{
    html += `<tr><td class="text-center">${{idx+1}}</td>`;
    cols.forEach(c => {{
      if (c.isStatus) {{
        const pct = r.status === 'u' ? 'OUT' : (r.chance + '%');
        html += `<td class="text-center">${{statusDotHtml(r.status, r.chance, r.news)}}<span style="font-size:11px;">${{pct}}</span></td>`;
      }} else if (c.isDC) {{
        const hi = (r.Pozycja === 'DEF' && r.DefCon90 >= 10) || ((r.Pozycja === 'MID' || r.Pozycja === 'FWD') && r.DefCon90 >= 12);
        html += `<td class="${{hi ? 'dc-hi' : ''}}">${{Number(r.DefCon90).toFixed(1)}}</td>`;
      }} else {{
        const val = c.fmt ? c.fmt(r[c.k]) : r[c.k];
        html += `<td class="${{c.cls || ''}}">${{escHtml(val)}}</td>`;
      }}
    }});
    html += '</tr>';
  }});
  document.getElementById('tbl-players').innerHTML = html + '</tbody>';
}}
function sortPlayers(c) {{ pSort = {{ col: c, asc: pSort.col === c ? !pSort.asc : false }}; renderPlayers(); }}

// ============================================================================
// 3. FDR
// ============================================================================
function setFdrMode(mode, btn) {{
  fdrMode = mode;
  document.querySelectorAll('#tab-fdr .mode-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderFDR();
}}
function renderFDR() {{
  let html = `<thead><tr>
    <th class="sticky-col">Klub</th>
    <th>FDR Ogólny${{tipIcon('FDR_ALL')}}</th>
    <th>Atak${{tipIcon('FDR_ATK')}}</th>
    <th>Obrona${{tipIcon('FDR_DEF')}}</th>`;
  gwMeta.forEach(g => {{
    const nowCls = g.gw === nextGwNum ? 'gw-now' : '';
    html += `<th class="${{nowCls}}">${{g.label}}<br><span style="font-weight:400;font-size:10px;">${{g.short_date}}</span></th>`;
  }});
  html += '</tr></thead><tbody>';
  dataFDR.forEach(r => {{
    html += `<tr><td class="text-left sticky-col"><b>${{escHtml(r.Klub)}}</b></td>`;
    html += `<td class="fdr-${{r.FDR_Overall}}">${{r.FDR_Overall}}</td>`;
    html += `<td class="fdr-${{r.FDR_Atak}}">${{r.FDR_Atak}}</td>`;
    html += `<td class="fdr-${{r.FDR_Obrona}}">${{r.FDR_Obrona}}</td>`;
    r.fixtures.forEach(fx => {{ html += `<td class="fdr-${{fx[fdrMode]}}">${{fx.text}}</td>`; }});
    html += '</tr>';
  }});
  document.getElementById('tbl-fdr').innerHTML = html + '</tbody>';
}}

// ============================================================================
// 4. KOKPIT (silnik xPts, paragony w dymkach, SFG, flagi zdrowia, link do Planera)
// ============================================================================
function getKokpitSortValue(row, col) {{
  if (['m1','m2','m3','m4','m5','m6'].includes(col)) return row[col].fdr;
  if (col.startsWith('xgc')) return row['m' + col.slice(3)].xgc;
  return row[col];
}}

function updateCmpButtons() {{
  const cnt = cmpPlayers.size;
  const btn = document.getElementById('kCmpOnlyBtn');
  const clr = document.getElementById('kCmpClearBtn');
  if (btn) {{
    btn.textContent = cmpOnlyMode ? `⚖️ Tylko porównywani (${{cnt}})` : `⚖️ Porównaj (${{cnt}})`;
    btn.classList.toggle('active', cmpOnlyMode);
  }}
  if (clr) clr.style.display = cnt > 0 ? 'inline-block' : 'none';
}}

function toggleCmpPlayer(playerName) {{
  if (!playerName) return;
  if (cmpPlayers.has(playerName)) cmpPlayers.delete(playerName);
  else cmpPlayers.add(playerName);
  if (cmpPlayers.size === 0) cmpOnlyMode = false;
  updateCmpButtons();
  renderKokpit();
}}

function toggleCmpOnly() {{
  if (!cmpOnlyMode && cmpPlayers.size === 0) {{
    showToast('☝️ Zaznacz ptaszkiem min. 1 zawodnika po lewej stronie nazwiska.');
    return;
  }}
  cmpOnlyMode = !cmpOnlyMode;
  updateCmpButtons();
  renderKokpit();
}}

function clearCmpPlayers() {{
  cmpPlayers.clear();
  cmpOnlyMode = false;
  updateCmpButtons();
  renderKokpit();
}}

function renderKokpit() {{
  const q = normStr(document.getElementById('kSearch').value);
  const qAlt = q.replace(/dj/g, 'd');
  const pos = document.getElementById('kPos').value;
  const maxP = parseFloat(document.getElementById('kPrice').value);
  const trend = document.getElementById('kTrend').value;
  const minSt = document.getElementById('kMinStat').value;
  const scen = document.getElementById('kScen').value;
  const onlyMine = document.getElementById('kOnlyMine').checked;
  const hideInj = document.getElementById('kHideInj').checked;
  const showTech = document.getElementById('kShowTech').checked;

  const mySquadSet = getMySquadSet();
  const myTargetsSet = getMyTargetsSet();

  const pinnedRows = dataKokpit
    .filter(r => cmpPlayers.has(r.Zawodnik))
    .sort((a, b) => cmpVal(getKokpitSortValue(a, kSort.col), getKokpitSortValue(b, kSort.col), kSort.asc));

  let otherRows = [];
  if (!cmpOnlyMode) {{
    otherRows = dataKokpit.filter(r => {{
      if (cmpPlayers.has(r.Zawodnik)) return false;
      if (q) {{
        const np = normStr(r.Zawodnik);
        const nk = normStr(r.Klub);
        if (!np.includes(q) && !np.includes(qAlt) && !nk.includes(q)) return false;
      }}
      if (pos !== 'ALL' && r.Pozycja !== pos) return false;
      if (r.Cena > maxP) return false;
      if (trend !== 'ALL' && r.Trend_Code !== trend) return false;
      if (minSt !== 'ALL' && r.Status_Min !== minSt) return false;
      if (scen !== 'ALL' && r.Szyfr !== scen) return false;
      if (onlyMine && !mySquadSet.has(r.Zawodnik)) return false;
      if (hideInj && (r.chance === 0 || r.status === 'u')) return false;
      return true;
    }});
    otherRows.sort((a, b) => cmpVal(getKokpitSortValue(a, kSort.col), getKokpitSortValue(b, kSort.col), kSort.asc));
  }}

  const rows = [...pinnedRows, ...otherRows];
  updateCmpButtons();
  document.getElementById('kCount').innerText = cmpOnlyMode
    ? `Porównywani gracze: ${{pinnedRows.length}}`
    : `Gracze w Kokpicie: ${{rows.length}}${{pinnedRows.length ? ` (w tym przypięci: ${{pinnedRows.length}})` : ' (>=50m sezon lub L5)'}}`;

  // Wyznacz liderów wśród przypiętych graczy (gdy zaznaczono >=2)
  const bestMap = {{}};
  if (pinnedRows.length >= 2) {{
    const minCols = ['Cena', 'xGC90_Team'];
    const maxCols = ['xMins', 'xGI90', 'DefCon90', 'Min_L5', 'xG_L5', 'xGI90_L5', 'Szansa_CS', 'xPts_GW', 'xPts_6GW', 'xPts_Val'];
    [...minCols, ...maxCols].forEach(col => {{
      const vals = pinnedRows.map(r => Number(r[col] ?? 0));
      const mn = Math.min(...vals);
      const mx = Math.max(...vals);
      if (mx - mn > 1e-9) {{
        bestMap[col] = minCols.includes(col) ? mn : mx;
      }}
    }});
  }}

  let cols = [
    {{ k: 'Zawodnik', lbl: 'Zawodnik', cls: 'text-left sticky-col', isPlayer: true }},
    {{ k: 'Klub', lbl: 'Klub', cls: 'text-left' }},
    {{ k: 'Pozycja', lbl: 'Poz', cls: 'text-center' }},
    {{ k: 'Cena', lbl: 'Cena', fmt: v => Number(v).toFixed(1) }},
    {{ k: 'Minuty', lbl: 'Min' }},
    {{ k: 'xMins', lbl: 'xMins', tip: 'K_XMINS' }},
    {{ k: 'xGI90', lbl: 'xGI90', fmt: v => Number(v).toFixed(2), tip: 'K_XGI90' }},
    {{ k: 'DefCon90', lbl: 'DefCon/90', isDC: true, tip: 'K_DEFCON90' }},
    {{ k: 'Min_L5', lbl: 'Min L5', thCls: 'l5-hdr', cls: 'l5-col', isMinL5: true, tip: 'K_MIN_L5' }},
    {{ k: 'xG_L5', lbl: 'xG L5', thCls: 'l5-hdr', cls: 'l5-col', fmt: v => Number(v).toFixed(2), tip: 'K_XG_L5' }},
    {{ k: 'xGI90_L5', lbl: 'xGI90 L5', thCls: 'l5-hdr', isL5Trend: true, tip: 'K_XGI90_L5' }},
    {{ k: 'xGC90_Team', lbl: 'xGC/90 Drużyny', fmt: v => Number(v).toFixed(2), tip: 'K_XGC_TEAM' }},
    {{ k: 'Szansa_CS', lbl: 'Szansa na CS', fmt: v => v + '%', tip: 'K_CS' }},
    {{ k: 'xPts_GW', lbl: `xPts ${{rollingGWs[0] || 'GW'}}`, thCls: 'xpts-hdr', isXpts1: true, tip: 'K_XPTS_GW' }},
  ];

  if (showTech) {{
    cols.push(
      {{ k: 'xPts_Atk1', lbl: 'xPts Atak', thCls: 'xpts-hdr', fmt: v => Number(v).toFixed(2) }},
      {{ k: 'xPts_Def1', lbl: 'xPts CS/Obr', thCls: 'xpts-hdr', fmt: v => Number(v).toFixed(2) }},
      {{ k: 'xPts_DC1', lbl: 'xPts DefCon', thCls: 'xpts-hdr', fmt: v => Number(v).toFixed(2) }},
      {{ k: 'xPts_Bon1', lbl: 'xPts Bon/K', thCls: 'xpts-hdr', fmt: v => Number(v).toFixed(2) }}
    );
  }}

  cols.push(
    {{ k: 'xPts_6GW', lbl: 'xPts 6GW', thCls: 'xpts-hdr', isXpts6: true, tip: 'K_XPTS_6GW' }},
    {{ k: 'xPts_Val', lbl: 'xPts/£', thCls: 'xpts-hdr', fmt: v => Number(v).toFixed(2), tip: 'K_XPTS_VAL' }},
    {{ k: 'Radar', lbl: 'Radar', cls: 'text-left', tip: 'K_RADAR' }},
    {{ k: 'Werdykt1', lbl: 'Werdykt (Atak)', cls: 'text-left', tip: 'K_W1' }},
    {{ k: 'Ocena_Obrony', lbl: 'Ocena obrony', cls: 'text-left', tip: 'K_OBR' }},
    {{ k: 'Werdykt2', lbl: 'Werdykt (Poz)', cls: 'text-left', tip: 'K_W2' }},
    {{ k: 'Posiadanie', lbl: 'Posiadanie', fmt: v => v + '%' }},
    {{ k: 'Status_EO', lbl: 'Status EO', cls: 'text-left', tip: 'K_EO' }},
    {{ k: 'm1', lbl: rollingGWs[0] || 'Mecz 1', isFix: true }},
    {{ k: 'xgc1', lbl: 'GC Rywala (H/A)', fmt: v => Number(v).toFixed(2), tip: 'K_GC_OPP' }},
    {{ k: 'm2', lbl: rollingGWs[1] || 'Mecz 2', isFix: true }}
  );
  if (showTech) cols.push({{ k: 'xgc2', lbl: 'xGC 2' }});
  cols.push({{ k: 'm3', lbl: rollingGWs[2] || 'Mecz 3', isFix: true }});
  if (showTech) cols.push({{ k: 'xgc3', lbl: 'xGC 3' }});
  cols.push({{ k: 'm4', lbl: rollingGWs[3] || 'Mecz 4', isFix: true }});
  if (showTech) cols.push({{ k: 'xgc4', lbl: 'xGC 4' }});
  cols.push({{ k: 'm5', lbl: rollingGWs[4] || 'Mecz 5', isFix: true }});
  if (showTech) cols.push({{ k: 'xgc5', lbl: 'xGC 5' }});
  cols.push({{ k: 'm6', lbl: rollingGWs[5] || 'Mecz 6', isFix: true }});
  if (showTech) cols.push({{ k: 'xgc6', lbl: 'xGC 6' }});

  cols.push({{ k: 'Status_Min', lbl: 'Status minutowy', cls: 'text-left' }});
  if (showTech) cols.push({{ k: 'Szyfr', lbl: 'Szyfr', cls: 'text-center' }});
  cols.push({{ k: 'Scenariusz', lbl: `Przewidywany Scenariusz (${{rollingGWs[0]}})`, isScen: true, tip: 'K_SCEN' }});

  let html = '<thead><tr><th>#</th>' + cols.map(c => {{
    const sticky = c.k === 'Zawodnik' ? 'sticky-col' : '';
    const extraTh = c.thCls || '';
    return `<th class="${{sticky}} ${{extraTh}}" onclick="sortKokpit('${{c.k}}')">${{c.lbl}}${{tipIcon(c.tip)}} ${{kSort.col===c.k ? (kSort.asc?'▲':'▼') : ''}}</th>`;
  }}).join('') + '</tr></thead><tbody>';

  let normIdx = 0;
  rows.forEach((r, idx) => {{
    const isPinned = cmpPlayers.has(r.Zawodnik);
    const isLastPinned = isPinned && idx === pinnedRows.length - 1 && otherRows.length > 0;
    const rowCls = isPinned ? (isLastPinned ? 'cmp-pinned cmp-pinned-last' : 'cmp-pinned') : '';
    const idxLabel = isPinned ? '📌' : (++normIdx);
    html += `<tr class="${{rowCls}}"><td class="text-center">${{idxLabel}}</td>`;
    cols.forEach(c => {{
      const isBest = isPinned && bestMap[c.k] !== undefined && Math.abs(Number(r[c.k] ?? 0) - bestMap[c.k]) < 1e-9;
      const bestCls = isBest ? ' cmp-best' : '';
      if (c.isPlayer) {{
        const chk = `<input type="checkbox" class="cmp-chk" data-p="${{escHtml(r.Zawodnik)}}" ${{isPinned ? 'checked' : ''}} title="Przypnij u góry do porównania" onclick="event.stopPropagation(); toggleCmpPlayer(this.dataset.p)">`;
        const dot = statusDotHtml(r.status, r.chance, r.news);
        const mine = mySquadSet.has(r.Zawodnik)
          ? `<span class="tag-icon" title="Ten zawodnik jest w Twoim składzie w Planerze">👕</span>`
          : '';
        const penTag = r.is_pen
          ? `<span class="tag-icon" title="1. wykonawca rzutów karnych (FPL API)">🎯</span>`
          : '';
        const spTag = r.is_setp
          ? `<span class="tag-icon" title="1. wykonawca rzutów rożnych / wolnych (FPL API)">🚩</span>`
          : '';
        const inBtn = (!mySquadSet.has(r.Zawodnik) && !myTargetsSet.has(r.Zawodnik))
          ? `<button class="btn-mini-in" data-p="${{escHtml(r.Zawodnik)}}" title="Dodaj do Celów IN w Planerze" onclick="event.stopPropagation(); addTargetFromKokpit(this.dataset.p)">+</button>`
          : (myTargetsSet.has(r.Zawodnik) ? `<span class="tag-icon" title="Już na liście Celów IN w Planerze">🎯IN</span>` : '');
        html += `<td class="${{c.cls}}">${{chk}}${{dot}}${{escHtml(r.Zawodnik)}}${{mine}}${{penTag}}${{spTag}}${{inBtn}}</td>`;
      }} else if (c.isXpts1) {{
        const note = r.chance < 100 ? `Uwzględniono flagę dostępności: ${{r.chance}}%` : `xMins bazowe: ${{r.xMins}} min`;
        const tipHtml = encodeURIComponent(buildXptsReceiptHtml(r.xPts_GW_Brk, `${{r.Zawodnik}} — ${{rollingGWs[0]}} (${{r.m1.text || 'BLANK'}})`, r.xPts_GW, note, r.xPts_GW_SD));
        html += `<td class="xpts-cell${{bestCls}}" data-tip-html="${{tipHtml}}" onclick="event.stopPropagation(); toggleInlineTip(this)" onmouseenter="showInlineTip(this)" onmouseleave="hideTip()">${{r.xPts_GW.toFixed(2)}}</td>`;
      }} else if (c.isXpts6) {{
        const tipHtml = encodeURIComponent(buildXpts6Html(r.xPts_6_List, r.Zawodnik, r.xPts_6GW));
        html += `<td class="xpts-cell${{bestCls}}" data-tip-html="${{tipHtml}}" onclick="event.stopPropagation(); toggleInlineTip(this)" onmouseenter="showInlineTip(this)" onmouseleave="hideTip()">${{r.xPts_6GW.toFixed(2)}}</td>`;
      }} else if (c.isDC) {{
        const hi = (r.Pozycja === 'DEF' && r.DefCon90 >= 10) || ((r.Pozycja === 'MID' || r.Pozycja === 'FWD') && r.DefCon90 >= 12);
        html += `<td class="${{hi ? 'dc-hi' : ''}}${{bestCls}}">${{Number(r.DefCon90).toFixed(1)}}</td>`;
      }} else if (c.isFix) {{
        const fx = r[c.k];
        html += `<td class="fdr-${{fx.fdr}}" title="Prognoza w tym meczu: ${{Number(fx.xp || 0).toFixed(2)}} xPts">${{fx.text}}</td>`;
      }} else if (c.isScen) {{
        html += `<td class="scen-${{r.Szyfr}}">${{r.Scenariusz}}</td>`;
      }} else if (c.isL5Trend) {{
        const tip = `Sezon xGI90: ${{r.xGI90.toFixed(2)}} | Ostatnie 5 GW xGI90: ${{r.xGI90_L5.toFixed(2)}} (${{r.Min_L5}} min)`;
        html += `<td class="trend-${{r.Trend_Code}}${{bestCls}}" title="${{tip}}">${{r.xGI90_L5.toFixed(2)}} ${{r.Trend_Icon}}</td>`;
      }} else if (c.isMinL5) {{
        const warnCls = r.Min_L5 < 175 ? 'min-warn' : 'l5-col';
        html += `<td class="${{warnCls}}${{bestCls}}" title="Suma minut w ostatnich 5 GW (${{Math.round(r.Min_L5/5)}} min/mecz)">${{r.Min_L5}}</td>`;
      }} else {{
        const raw = getKokpitSortValue(r, c.k);
        html += `<td class="${{c.cls || ''}}${{bestCls}}">${{escHtml(c.fmt ? c.fmt(raw) : raw)}}</td>`;
      }}
    }});
    html += '</tr>';
  }});
  document.getElementById('tbl-kokpit').innerHTML = html + '</tbody>';
}}
function sortKokpit(c) {{ kSort = {{ col: c, asc: kSort.col === c ? !kSort.asc : false }}; renderKokpit(); }}

// ============================================================================
// 5. SKANER WILDCARD I FREE HIT
// ============================================================================
function verdClass(v) {{
  if (v.includes('💣')) return 'verd-bomb';
  if (v.includes('✅')) return 'verd-ok';
  if (v.includes('⚠️')) return 'verd-warn';
  return 'text-left';
}}
function renderScanner() {{
  const scope = document.getElementById('sScope').value;
  const rows = scope === 'FUTURE' ? dataScanner.filter(r => r.GW >= nextGwNum) : dataScanner;
  let html = `<thead><tr>
    <th>GW</th>
    <th>Data</th>
    <th>Skaner Free Hit${{tipIcon('S_FH_SC')}}</th>
    <th>Werdykt Free Hit${{tipIcon('S_FH_VR')}}</th>
    <th>Skaner Wildcard (5 GW)${{tipIcon('S_WC_SC')}}</th>
    <th>Werdykt Wildcard${{tipIcon('S_WC_VR')}}</th>
    <th>Top 5 klubów w tej kolejce</th>
  </tr></thead><tbody>`;
  rows.forEach(r => {{
    const hi = r.GW === nextGwNum ? 'gw-highlight' : '';
    html += `<tr class="${{hi}}">
      <td class="text-center"><b>GW${{r.GW}}</b></td>
      <td class="text-center">${{r.Data}}</td>
      <td><b>${{r.FH_Score.toFixed(2)}}</b></td>
      <td class="${{verdClass(r.FH_Verdict)}}">${{r.FH_Verdict}}</td>
      <td><b>${{r.WC_Score.toFixed(2)}}</b></td>
      <td class="${{verdClass(r.WC_Verdict)}}">${{r.WC_Verdict}}</td>
      <td class="text-left" style="font-size:11.5px; color:#444;">${{escHtml(r.Top5_Kluby)}}</td>
    </tr>`;
  }});
  document.getElementById('tbl-scanner').innerHTML = html + '</tbody>';

  let cHtml = '<thead><tr><th class="sticky-col">Klub (Tabela chipów)</th>';
  gwMeta.forEach(g => {{ cHtml += `<th class="${{g.gw===nextGwNum?'gw-now':''}}">${{g.label}}</th>`; }});
  cHtml += '</tr></thead><tbody>';
  dataChips.forEach(r => {{
    cHtml += `<tr><td class="text-left sticky-col"><b>${{escHtml(r.Klub)}}</b></td>`;
    r.scores.forEach(sc => {{
      let bg = sc >= 2.2 ? 'background:#d4edda;font-weight:700;' : (sc >= 1.7 ? 'background:#eef9f0;' : (sc <= 0.9 ? 'color:#999;' : ''));
      cHtml += `<td style="${{bg}}">${{sc.toFixed(2)}}</td>`;
    }});
    cHtml += '</tr>';
  }});
  document.getElementById('tbl-chips').innerHTML = cHtml + '</tbody>';
}}

// ============================================================================
// 6. PLANER (z pełną integracją xPts, prognozą XI, kapitanem i Auto-ławką xPts)
// ============================================================================
function getPlayerGwXptsObj(playerName, gw) {{
  const rec = planerXptsMap[playerName];
  if (!rec || !rec.gws) return {{ t: 0.0, b: [0,0,0,0,0,0,0,0,0], v: 0.0, cv: 0.0 }};
  return rec.gws[String(gw)] || {{ t: 0.0, b: [0,0,0,0,0,0,0,0,0], v: 0.0, cv: 0.0 }};
}}

function getPlayer6GwXpts(playerName) {{
  const rec = planerXptsMap[playerName];
  return rec ? Number(rec.x6 || 0) : 0.0;
}}

function sortSquadByPosition() {{
  const indexed = planerState.squad.map((row, i) => {{
    const pInfo = findExactPlayer(row.player);
    const rank = pInfo ? (POS_RANK[pInfo.Pozycja] || 5) : 6;
    return {{ row, rank, origIdx: i }};
  }});
  indexed.sort((a, b) => a.rank - b.rank || a.origIdx - b.origIdx);
  planerState.squad = indexed.map(x => x.row);
}}

let ddCtx = {{ inputEl: null, section: null, idx: null, matches: [], activeIdx: 0, picked: false }};

function searchCatalog(query) {{
  const q = normStr(query);
  const qAlt = q.replace(/dj/g, 'd');
  if (!q) return dataCatalog.slice(0, 25);
  const scored = [];
  for (const p of dataCatalog) {{
    const full = normStr(p.player);
    const web = normStr(p.web_name);
    const club = normStr(p.team_short);
    if (full.startsWith(q) || web.startsWith(q) || full.startsWith(qAlt) || web.startsWith(qAlt)) scored.push({{ p, score: 1 }});
    else if (full.includes(' ' + q) || full.includes(' ' + qAlt)) scored.push({{ p, score: 2 }});
    else if (full.includes(q) || web.includes(q) || full.includes(qAlt) || web.includes(qAlt)) scored.push({{ p, score: 3 }});
    else if (club === q) scored.push({{ p, score: 4 }});
  }}
  scored.sort((a, b) => a.score - b.score || a.p.player.localeCompare(b.p.player));
  return scored.slice(0, 25).map(x => x.p);
}}

function positionDropdown(inputEl) {{
  const menu = document.getElementById('playerDropdownMenu');
  const rect = inputEl.getBoundingClientRect();
  const spaceBelow = window.innerHeight - rect.bottom;
  menu.style.left = Math.min(rect.left, window.innerWidth - 305) + 'px';
  if (spaceBelow < 220 && rect.top > 240) {{
    menu.style.top = 'auto';
    menu.style.bottom = (window.innerHeight - rect.top + 2) + 'px';
  }} else {{
    menu.style.bottom = 'auto';
    menu.style.top = (rect.bottom + 2) + 'px';
  }}
}}

function openPlayerDropdown(inputEl, section, idx) {{
  ddCtx.inputEl = inputEl;
  ddCtx.section = section;
  ddCtx.idx = idx;
  ddCtx.picked = false;
  ddCtx.activeIdx = 0;
  renderPlayerDropdown(inputEl.value);
}}

function renderPlayerDropdown(query) {{
  const menu = document.getElementById('playerDropdownMenu');
  if (!ddCtx.inputEl) {{ menu.style.display = 'none'; return; }}
  ddCtx.matches = searchCatalog(query);
  if (ddCtx.activeIdx >= ddCtx.matches.length) ddCtx.activeIdx = 0;
  positionDropdown(ddCtx.inputEl);

  if (!ddCtx.matches.length) {{
    menu.innerHTML = `<div class="dd-empty">❌ Brak takiego zawodnika w bazie FPL</div>`;
    menu.style.display = 'block';
    return;
  }}

  menu.innerHTML = ddCtx.matches.map((p, i) => `
    <div class="dd-item ${{i === ddCtx.activeIdx ? 'active' : ''}}"
         onmousedown="event.preventDefault(); selectDropdownPlayer(${{i}})">
      <span><b>${{escHtml(p.player)}}</b></span>
      <span class="dd-meta">${{p.team_short}} · ${{p.Pozycja}} · £${{p.Cena.toFixed(1)}}</span>
    </div>
  `).join('');
  menu.style.display = 'block';
}}

function selectDropdownPlayer(matchIdx) {{
  const chosen = ddCtx.matches[matchIdx];
  if (!chosen || !ddCtx.section) return;
  const sec = ddCtx.section;
  ddCtx.picked = true;
  planerState[sec][ddCtx.idx].player = chosen.player;
  if (sec === 'squad') {{
    sortSquadByPosition();
    lastPlacedPlayer = chosen.player;
    showToast(`✅ ${{chosen.player}} trafił do strefy ${{chosen.Pozycja}}`);
  }}
  savePlanerState();
  closePlayerDropdown();
  renderPlaner();
  renderKokpit();
}}

function handleComboKeydown(ev, section, idx) {{
  const menu = document.getElementById('playerDropdownMenu');
  const isOpen = menu.style.display === 'block';
  if (ev.key === 'ArrowDown') {{
    ev.preventDefault();
    if (!isOpen) openPlayerDropdown(ev.target, section, idx);
    else if (ddCtx.matches.length) {{
      ddCtx.activeIdx = (ddCtx.activeIdx + 1) % ddCtx.matches.length;
      renderPlayerDropdown(ev.target.value);
    }}
  }} else if (ev.key === 'ArrowUp') {{
    ev.preventDefault();
    if (isOpen && ddCtx.matches.length) {{
      ddCtx.activeIdx = (ddCtx.activeIdx - 1 + ddCtx.matches.length) % ddCtx.matches.length;
      renderPlayerDropdown(ev.target.value);
    }}
  }} else if (ev.key === 'Enter') {{
    ev.preventDefault();
    if (ev.target.value.trim() === '') {{
      ddCtx.picked = true;
      planerState[section][idx].player = '';
      if (section === 'squad') sortSquadByPosition();
      savePlanerState();
      closePlayerDropdown();
      renderPlaner();
      renderKokpit();
    }} else if (ddCtx.matches.length) {{
      selectDropdownPlayer(ddCtx.activeIdx);
    }} else {{
      ev.target.classList.add('invalid-flash');
      showToast('⚠️ Wybierz zawodnika z rozwijanej listy — brak takiego piłkarza w bazie.');
    }}
  }} else if (ev.key === 'Escape') {{
    ev.preventDefault();
    ev.target.value = planerState[section][idx].player || '';
    closePlayerDropdown();
    ev.target.blur();
  }}
}}

function handleComboBlur(inputEl, section, idx) {{
  setTimeout(() => {{
    if (ddCtx.picked) {{ ddCtx.picked = false; return; }}
    const typed = inputEl.value.trim();
    const prevVal = planerState[section][idx].player || '';
    closePlayerDropdown();

    if (typed === '') {{
      if (prevVal !== '') {{
        planerState[section][idx].player = '';
        if (section === 'squad') sortSquadByPosition();
        savePlanerState();
        renderPlaner();
        renderKokpit();
      }}
      return;
    }}
    const exact = findExactPlayer(typed);
    if (exact) {{
      if (exact.player !== prevVal) {{
        planerState[section][idx].player = exact.player;
        if (section === 'squad') {{
          sortSquadByPosition();
          lastPlacedPlayer = exact.player;
          showToast(`✅ ${{exact.player}} trafił do strefy ${{exact.Pozycja}}`);
        }}
        savePlanerState();
        renderPlaner();
        renderKokpit();
      }} else {{
        inputEl.value = exact.player;
      }}
    }} else {{
      inputEl.value = prevVal;
      inputEl.classList.add('invalid-flash');
      setTimeout(() => inputEl.classList.remove('invalid-flash'), 900);
      showToast('⚠️ Wybierz piłkarza z rozwijanej listy (kliknięciem lub Enterem).');
    }}
  }}, 120);
}}

function closePlayerDropdown() {{
  document.getElementById('playerDropdownMenu').style.display = 'none';
  ddCtx.inputEl = null;
}}

window.addEventListener('resize', closePlayerDropdown);
document.addEventListener('scroll', (e) => {{
  if (e.target && e.target.id === 'playerDropdownMenu') return;
  closePlayerDropdown();
}}, true);

function getPosFixture(teamShort, pos, gw) {{
  const fx = (teamFixShort[teamShort] || {{}})[String(gw)];
  if (!fx) return {{ text: '—', fdr: 0 }};
  const fdr = (pos === 'MID' || pos === 'FWD') ? fx.fdr_atk : fx.fdr_def;
  return {{ text: fx.text, fdr: fdr }};
}}

function calcPlanerDecision(row, pInfo, isSquad) {{
  if (!row.player || !row.player.trim()) return {{ text: '', cls: '', tip: '' }};
  if (!pInfo) return {{ text: 'Wybierz z listy', cls: '', tip: 'Wybierz poprawnego zawodnika z listy' }};
  if (isSquad && row.status === '🪵 Słup') return {{ text: 'Trzymaj (Słup na ławce)', cls: 'dec-hold', tip: 'Status Słup na ławce' }};
  if (pInfo.chance === 0 || pInfo.status === 'u') {{
    return {{ text: '🚑 Kontuzja / 0%', cls: 'dec-now', tip: pInfo.news || 'Zawodnik niedostępny (0%)' }};
  }}
  if (row.status === '💎 Premium') return {{ text: 'Trzymaj (Premium)', cls: 'dec-hold', tip: 'Status Premium' }};

  const inGwNum = !isSquad ? parseInt(row.inGw, 10) : NaN;
  let checkGws = (!isSquad && !isNaN(inGwNum)) ? planerGWs.filter(g => g >= inGwNum) : planerGWs;
  if (!checkGws.length) checkGws = planerGWs;

  const winLen = Math.min(4, checkGws.length);
  const priceFactor = (pInfo.Pozycja === 'GKP' || pInfo.Pozycja === 'DEF')
    ? Math.max(0.75, Math.min(1.25, pInfo.Cena / 5.0))
    : Math.max(0.72, Math.min(1.30, pInfo.Cena / 6.5));
  const baseCut = ((pInfo.Pozycja === 'GKP' || pInfo.Pozycja === 'DEF') ? 11.5 : 13.5) * priceFactor;

  let decayWeightSum = 0;
  for (let j = 0; j < winLen; j++) decayWeightSum += Math.pow(GW_DECAY, j);
  const cut = baseCut * (decayWeightSum / 4.0);

  const gwsXp = checkGws.map(gw => ({{
    gw,
    xp: getPlayerGwXptsObj(pInfo.player, gw).t,
    fx: getPosFixture(pInfo.team_short, pInfo.Pozycja, gw).text
  }}));

  for (let i = 0; i <= gwsXp.length - winLen; i++) {{
    let sum = 0;
    for (let j = 0; j < winLen; j++) sum += gwsXp[i + j].xp * Math.pow(GW_DECAY, j);
    if (sum < cut) {{
      const slice = gwsXp.slice(i, i + winLen);
      const reason = `Słabe ${{winLen}} GW (zdyskontowane ${{sum.toFixed(1)}} < ${{cut.toFixed(1)}} xPts dla ceny £${{pInfo.Cena.toFixed(1)}}m): ` +
        slice.map(s => `GW${{s.gw}} ${{s.fx}} (${{s.xp.toFixed(1)}})`).join(', ');
      if (i === 0) return {{ text: `🚨 Słabe ${{winLen}}GW TERAZ (${{sum.toFixed(1)}})`, cls: 'dec-now', tip: reason }};
      if (i === 1) return {{ text: `⏳ Spadek xPts od GW${{gwsXp[1].gw}} (${{sum.toFixed(1)}})`, cls: 'dec-soon', tip: reason }};
      return {{ text: `📅 Spadek xPts od GW${{gwsXp[i].gw}} (${{sum.toFixed(1)}})`, cls: 'dec-plan', tip: reason }};
    }}
  }}
  return {{ text: '✅ Mocny', cls: 'dec-ok', tip: `W każdym oknie ${{winLen}} GW zdyskontowana prognoza ≥ ${{cut.toFixed(1)}} xPts` }};
}}

function isBenchInGw(playerName, gw) {{
  return (planerState.benchMap[String(gw)] || []).includes(playerName);
}}
function toggleBenchInGw(playerName, gw) {{
  if (!playerName) return;
  const key = String(gw);
  if (!planerState.benchMap[key]) planerState.benchMap[key] = [];
  const idx = planerState.benchMap[key].indexOf(playerName);
  if (idx >= 0) planerState.benchMap[key].splice(idx, 1);
  else planerState.benchMap[key].push(playerName);
  savePlanerState();
  renderPlaner();
}}
function setPlanerCellMode(mode, btn) {{
  planerCellMode = mode;
  ['pViewTxt', 'pViewNum', 'pViewXp'].forEach(id => document.getElementById(id).classList.remove('active'));
  btn.classList.add('active');
  renderPlaner();
}}
function updatePlanerField(section, idx, field, val) {{
  planerState[section][idx][field] = val;
  savePlanerState();
  renderPlaner();
}}
function addPlanerRow(section) {{
  if (section === 'squad') planerState.squad.push({{ player: '', status: '', outGw: '' }});
  else planerState.targets.push({{ player: '', status: '', inGw: String(nextGwNum) }});
  savePlanerState();
  renderPlaner();
  setTimeout(() => {{
    const inputs = document.querySelectorAll(`input[data-section="${{section}}"]`);
    if (inputs.length) inputs[inputs.length - 1].focus();
  }}, 30);
}}
function deletePlanerRow(section, idx) {{
  planerState[section].splice(idx, 1);
  savePlanerState();
  renderPlaner();
  renderKokpit();
}}
function promoteTargetToSquad(idx) {{
  const t = planerState.targets[idx];
  if (!t || !t.player) return;
  const pInfo = findExactPlayer(t.player);
  planerState.squad.push({{ player: t.player, status: t.status, outGw: '' }});
  planerState.targets.splice(idx, 1);
  sortSquadByPosition();
  lastPlacedPlayer = t.player;
  savePlanerState();
  renderPlaner();
  renderKokpit();
  showToast(`⬆️ ${{t.player}} wskoczył prosto do strefy ${{pInfo ? pInfo.Pozycja : 'składu'}}!`);
}}
function exportPlaner() {{
  const txt = JSON.stringify(planerState, null, 2);
  if (navigator.clipboard) navigator.clipboard.writeText(txt).catch(() => {{}});
  prompt("Skopiuj poniższy JSON (został też skopiowany do schowka):", txt);
}}
function importPlaner() {{
  const raw = prompt("Wklej wcześniej wyeksportowany JSON Planera:");
  if (!raw) return;
  try {{
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed.squad) && Array.isArray(parsed.targets)) {{
      parsed.benchMap = parsed.benchMap || {{}};
      migrateSavedNames(parsed);
      planerState = parsed;
      sortSquadByPosition();
      savePlanerState();
      renderPlaner();
      renderKokpit();
      showToast("✅ Zaimportowano stan Planera!");
    }} else alert("❌ Nieprawidłowy format danych.");
  }} catch (e) {{ alert("❌ Błąd parsowania JSON: " + e.message); }}
}}
function resetPlaner() {{
  if (!confirm("Przywrócić domyślny skład i cele?")) return;
  planerState = {{
    squad: JSON.parse(JSON.stringify(defaultSquad)),
    targets: JSON.parse(JSON.stringify(defaultTargets)),
    benchMap: {{}}
  }};
  sortSquadByPosition();
  savePlanerState();
  renderPlaner();
  renderKokpit();
}}

function buildPlanerRowsHtml(section) {{
  const isSquad = section === 'squad';
  const rows = planerState[section];
  let html = '';
  let prevZone = null;

  rows.forEach((r, idx) => {{
    const pInfo = findExactPlayer(r.player);
    const teamShort = pInfo ? pInfo.team_short : '—';
    const pos = pInfo ? pInfo.Pozycja : '—';
    const price = pInfo ? pInfo.Cena.toFixed(1) : '—';
    const x6 = pInfo ? getPlayer6GwXpts(pInfo.player).toFixed(1) : '—';
    const dec = calcPlanerDecision(r, pInfo, isSquad);
    const boundGw = parseInt(isSquad ? r.outGw : r.inGw, 10);

    let rowClasses = [];
    if (isSquad) {{
      const zone = pInfo ? pInfo.Pozycja : 'NEW';
      rowClasses.push('zone-' + zone);
      if (prevZone !== null && prevZone !== zone) rowClasses.push('zone-border-top');
      if (idx === rows.length - 1) rowClasses.push('zone-border-bottom');
      prevZone = zone;
      if (lastPlacedPlayer && pInfo && pInfo.player === lastPlacedPlayer) rowClasses.push('just-placed');
    }} else {{
      rowClasses.push('zone-NEW');
    }}

    const safeName = escHtml(r.player || '');
    const dotHtml = pInfo ? statusDotHtml(pInfo.status, pInfo.chance, pInfo.news) : '';
    const stOpts = ['', '💎 Premium', '🪵 Słup', '♻️ Rotacja'].map(s =>
      `<option value="${{s}}" ${{r.status===s?'selected':''}}>${{s || '—'}}</option>`
    ).join('');

    html += `<tr class="${{rowClasses.join(' ')}}">
      <td class="text-left sticky-col">
        <div class="p-combo-wrap">
          ${{dotHtml}}
          <input class="p-input" data-section="${{section}}" type="text" autocomplete="off" value="${{safeName}}" placeholder="Wpisz i wybierz z listy..."
                 onfocus="this.select(); openPlayerDropdown(this, '${{section}}', ${{idx}})"
                 oninput="renderPlayerDropdown(this.value)"
                 onkeydown="handleComboKeydown(event, '${{section}}', ${{idx}})"
                 onblur="handleComboBlur(this, '${{section}}', ${{idx}})">
        </div>
      </td>
      <td class="text-center">
        <select class="p-sel" onchange="updatePlanerField('${{section}}', ${{idx}}, 'status', this.value)">${{stOpts}}</select>
      </td>
      <td class="text-center"><b>${{teamShort}}</b></td>
      <td class="text-center"><b>${{pos}}</b></td>
      <td>${{price}}</td>
      <td class="xpts-cell" style="cursor:default; text-decoration:none;">${{x6}}</td>`;

    planerGWs.forEach(gw => {{
      const fx = pInfo ? getPosFixture(pInfo.team_short, pInfo.Pozycja, gw) : {{ text: '—', fdr: 0 }};
      const xpObj = pInfo ? getPlayerGwXptsObj(pInfo.player, gw) : {{ t: 0, b: [0,0,0,0,0,0,0,0,0] }};
      const inactive = !isNaN(boundGw) && (isSquad ? (gw >= boundGw) : (gw < boundGw));
      const benched = !inactive && pInfo && isBenchInGw(pInfo.player, gw);

      let disp, colorCls;
      if (planerCellMode === 'num') {{
        disp = fx.fdr || '—';
        colorCls = 'fdr-' + fx.fdr;
      }} else if (planerCellMode === 'xpts') {{
        disp = pInfo ? xpObj.t.toFixed(1) : '—';
        colorCls = pInfo ? xptsTierClass(xpObj.t) : 'fdr-0';
      }} else {{
        disp = fx.text;
        colorCls = 'fdr-' + fx.fdr;
      }}

      const badge = benched ? `<span class="badge-mini">Ł</span>` : '';
      const cls = `cell-fix ${{colorCls}} ${{inactive ? 'cell-inactive' : ''}} ${{benched ? 'cell-bench' : ''}}`;
      const tipTxt = pInfo ? `${{fx.text}} · Prognoza: ${{xpObj.t.toFixed(2)}} xPts (kliknij: przełącz XI / Ławka w GW${{gw}})` : '';
      const dataAttrs = pInfo
        ? `data-player="${{escHtml(pInfo.player)}}" data-gw="${{gw}}" onclick="toggleBenchInGw(this.dataset.player, Number(this.dataset.gw))"`
        : '';
      html += `<td class="${{cls}}" ${{dataAttrs}} title="${{escHtml(tipTxt)}}">${{disp}}${{badge}}</td>`;
    }});

    const gwField = isSquad ? 'outGw' : 'inGw';
    const gwVal = escHtml(r[gwField] || '');
    const gwPrefix = isSquad ? 'OUT' : 'IN';
    const extraBtn = !isSquad
      ? `<button class="act-btn" title="Przenieś do właściwej strefy w składzie" onclick="promoteTargetToSquad(${{idx}})">⬆️</button> `
      : (pInfo ? `<button class="act-btn ${{repTargetPlayer === pInfo.player ? 'primary' : ''}}" data-p="${{escHtml(pInfo.player)}}" title="Znajdź zamiennika za tego gracza" onclick="openReplacer(this.dataset.p)">🔄</button> ` : '');

    html += `
      <td class="${{dec.cls}}" title="${{escHtml(dec.tip)}}">${{dec.text}}</td>
      <td class="text-center">
        <input class="p-gw-in" type="number" min="1" max="38" value="${{gwVal}}" placeholder="${{gwPrefix}}"
               title="${{isSquad ? 'Numer kolejki sprzedaży (OUT)' : 'Numer kolejki zakupu (IN)'}}"
               onchange="updatePlanerField('${{section}}', ${{idx}}, '${{gwField}}', this.value)">
      </td>
      <td class="text-center">${{extraBtn}}<button class="act-btn danger" title="Usuń wiersz" onclick="deletePlanerRow('${{section}}', ${{idx}})">✕</button></td>
    </tr>`;
  }});
  return html;
}}

function renderPlanerMainTable() {{
  sortSquadByPosition();
  const totalCols = 6 + planerGWs.length + 3;

  const counts = {{ GKP: 0, DEF: 0, MID: 0, FWD: 0 }};
  planerState.squad.forEach(r => {{
    const p = findExactPlayer(r.player);
    if (p && counts[p.Pozycja] !== undefined) counts[p.Pozycja]++;
  }});
  const pillsHtml = `<span class="pos-pills">
    <span class="pos-pill p-GKP">GKP: ${{counts.GKP}}</span>
    <span class="pos-pill p-DEF">DEF: ${{counts.DEF}}</span>
    <span class="pos-pill p-MID">MID: ${{counts.MID}}</span>
    <span class="pos-pill p-FWD">FWD: ${{counts.FWD}}</span>
  </span>`;

  let html = `<thead><tr>
    <th class="sticky-col">Zawodnik (wybór z listy)</th>
    <th>Status${{tipIcon('PLR_STATUS')}}</th>
    <th>Klub</th><th>Poz</th><th>Cena</th>
    <th class="xpts-hdr">xPts 6GW${{tipIcon('K_XPTS_6GW')}}</th>`;
  planerGWs.forEach(gw => {{
    const hi = gw === selectedLineupGw ? 'gw-now' : '';
    html += `<th class="${{hi}}" onclick="selectLineupGw(${{gw}})" title="Kliknij, aby zobaczyć przymiarkę na GW${{gw}}">GW${{gw}}</th>`;
  }});
  html += `<th>Decyzja${{tipIcon('PLR_DEC')}}</th><th>OUT / IN${{tipIcon('PLR_OUTIN')}}</th><th>Akcje</th></tr></thead><tbody>`;

  html += `<tr class="sec-divider-row"><td colspan="${{totalCols}}">👕 TWÓJ SKŁAD (podzielony na strefy pozycji) ${{pillsHtml}}</td></tr>`;
  html += buildPlanerRowsHtml('squad');

  html += `<tr class="sec-divider-row"><td colspan="${{totalCols}}">🎯 CELE TRANSFEROWE — IN (kliknij ⬆️, aby przenieść gracza prosto do jego strefy pozycji wyżej)</td></tr>`;
  html += buildPlanerRowsHtml('targets');

  document.getElementById('tbl-planer-main').innerHTML = html + '</tbody>';
  lastPlacedPlayer = null;
}}

function getActivePlayersForGw(gw) {{
  const activePlayers = [];
  const seen = new Set();

  planerState.squad.forEach(r => {{
    const outGw = parseInt(r.outGw, 10);
    if (!isNaN(outGw) && gw >= outGw) return;
    const pInfo = findExactPlayer(r.player);
    if (pInfo && !seen.has(pInfo.player)) {{
      seen.add(pInfo.player);
      activePlayers.push({{ ...pInfo, status_planer: r.status, source: 'Skład' }});
    }}
  }});
  planerState.targets.forEach(r => {{
    const inGw = parseInt(r.inGw, 10);
    if (isNaN(inGw) || gw < inGw) return;
    const pInfo = findExactPlayer(r.player);
    if (pInfo && !seen.has(pInfo.player)) {{
      seen.add(pInfo.player);
      activePlayers.push({{ ...pInfo, status_planer: r.status, source: 'IN' }});
    }}
  }});
  return activePlayers;
}}

// Optymalna Auto-ławka po najwyższej sumie xPts z zachowaniem legalnej formacji FPL
function autoPickBenchForGw() {{
  const gw = selectedLineupGw;
  const active = getActivePlayersForGw(gw).map(p => {{
    const xpObj = getPlayerGwXptsObj(p.player, gw);
    const isSlup = p.status_planer === '🪵 Słup';
    let effScore = xpObj.t;
    if (xpObj.t <= 0.05) effScore = -100.0;
    else if (isSlup) effScore = xpObj.t - 2.0;
    return {{ ...p, xp: xpObj.t, effScore }};
  }});

  const gkps = active.filter(p => p.Pozycja === 'GKP').sort((a, b) => b.effScore - a.effScore || b.Cena - a.Cena);
  const defs = active.filter(p => p.Pozycja === 'DEF').sort((a, b) => b.effScore - a.effScore || b.Cena - a.Cena);
  const mids = active.filter(p => p.Pozycja === 'MID').sort((a, b) => b.effScore - a.effScore || b.Cena - a.Cena);
  const fwds = active.filter(p => p.Pozycja === 'FWD').sort((a, b) => b.effScore - a.effScore || b.Cena - a.Cena);

  const picked = new Set();
  if (gkps.length >= 1) picked.add(gkps[0].player);

  let bestScore = -1e9;
  let bestOut = [];
  for (let d = 3; d <= Math.min(5, defs.length); d++) {{
    for (let m = 2; m <= Math.min(5, mids.length); m++) {{
      const f = 10 - d - m;
      if (f < 1 || f > Math.min(3, fwds.length)) continue;
      const cand = [...defs.slice(0, d), ...mids.slice(0, m), ...fwds.slice(0, f)];
      const sc = cand.reduce((s, x) => s + x.effScore, 0);
      if (sc > bestScore) {{
        bestScore = sc;
        bestOut = cand;
      }}
    }}
  }}

  if (bestOut.length) {{
    bestOut.forEach(x => picked.add(x.player));
  }} else {{
    const outAll = active.filter(p => p.Pozycja !== 'GKP').sort((a, b) => b.effScore - a.effScore);
    outAll.slice(0, 10).forEach(x => picked.add(x.player));
  }}

  planerState.benchMap[String(gw)] = active.filter(p => !picked.has(p.player)).map(p => p.player);
  savePlanerState();
  renderPlaner();
  showToast(`⚡ Ustawiono optymalną XI pod najwyższe xPts na GW${{gw}}!`);
}}

function selectLineupGw(gw) {{
  selectedLineupGw = gw;
  renderPlaner();
}}

function renderLineupTables() {{
  let pills = '<b style="margin-right:4px;font-size:12px;">Wybierz kolejkę:</b>';
  planerGWs.forEach(gw => {{
    pills += `<button class="gw-pill ${{gw===selectedLineupGw?'active':''}}" onclick="selectLineupGw(${{gw}})">GW${{gw}}</button>`;
  }});
  document.getElementById('planerGwPills').innerHTML = pills;

  const activePlayers = getActivePlayersForGw(selectedLineupGw);
  const xi = [], bench = [];

  activePlayers.forEach(p => {{
    const fx = getPosFixture(p.team_short, p.Pozycja, selectedLineupGw);
    const xpObj = getPlayerGwXptsObj(p.player, selectedLineupGw);
    const item = {{ ...p, fx, xp: xpObj.t, brk: xpObj.b, v: xpObj.v || 0, cv: xpObj.cv || 0 }};
    if (isBenchInGw(p.player, selectedLineupGw)) bench.push(item);
    else xi.push(item);
  }});
  xi.sort((a, b) => POS_RANK[a.Pozycja] - POS_RANK[b.Pozycja] || b.xp - a.xp);
  bench.sort((a, b) => POS_RANK[a.Pozycja] - POS_RANK[b.Pozycja] || b.xp - a.xp);

  const capPlayer = xi.length ? xi.reduce((best, cur) => (cur.xp > best.xp ? cur : best), xi[0]) : null;

  function buildMiniTable(list, isXi) {{
    let h = `<thead><tr><th>Poz</th><th>Zawodnik</th><th>Klub</th><th>Cena</th><th>GW${{selectedLineupGw}}</th><th class="xpts-hdr">xPts</th><th>Akcja</th></tr></thead><tbody>`;
    if (!list.length) {{
      h += `<tr><td colspan="7" style="color:#888;padding:12px;">Brak zawodników</td></tr>`;
    }} else {{
      let prevP = null;
      list.forEach(p => {{
        const dot = statusDotHtml(p.status, p.chance, p.news);
        const inTag = p.source === 'IN' ? `<span style="font-size:10px;background:#107c41;color:#fff;padding:1px 4px;border-radius:3px;margin-right:4px;">IN</span>` : '';
        const capTag = (isXi && capPlayer && capPlayer.player === p.player && p.xp > 0) ? `<span class="cap-badge" title="Sugerowany kapitan (najwyższe xPts w XI)">C</span>` : '';
        const btnLbl = isXi ? '→ Ławka' : '← Do XI';
        const sepCls = (prevP !== null && prevP !== p.Pozycja) ? 'zone-border-top' : '';
        prevP = p.Pozycja;
        const note = (selectedLineupGw === nextGwNum && p.chance < 100) ? `Flaga dostępności: ${{p.chance}}%` : '';
        const tipHtml = encodeURIComponent(buildXptsReceiptHtml(p.brk, `${{p.player}} — GW${{selectedLineupGw}} (${{p.fx.text}})`, p.xp, note, Math.sqrt(p.v || 0)));
        h += `<tr class="zone-${{p.Pozycja}} ${{sepCls}}">
          <td><b>${{p.Pozycja}}</b></td>
          <td class="text-left">${{dot}}${{inTag}}${{escHtml(p.player)}}${{capTag}}</td>
          <td>${{p.team_short}}</td>
          <td>£${{p.Cena.toFixed(1)}}</td>
          <td class="fdr-${{p.fx.fdr}} cell-fix">${{p.fx.text}}</td>
          <td class="xpts-cell" data-tip-html="${{tipHtml}}" onclick="event.stopPropagation(); toggleInlineTip(this)" onmouseenter="showInlineTip(this)" onmouseleave="hideTip()">${{p.xp.toFixed(2)}}</td>
          <td><button class="act-btn" data-player="${{escHtml(p.player)}}" data-gw="${{selectedLineupGw}}" onclick="toggleBenchInGw(this.dataset.player, Number(this.dataset.gw))">${{btnLbl}}</button></td>
        </tr>`;
      }});
    }}
    return h + '</tbody>';
  }}

  document.getElementById('tbl-lineup-xi').innerHTML = buildMiniTable(xi, true);
  document.getElementById('tbl-lineup-bench').innerHTML = buildMiniTable(bench, false);
  document.getElementById('xiCountBadge').innerText = `${{xi.length}} / 11`;
  document.getElementById('benchCountBadge').innerText = `${{bench.length}} graczy`;
  document.getElementById('lineupGwInfo').innerText = `Aktywna kadra w GW${{selectedLineupGw}}: ${{activePlayers.length}} graczy`;

  const cntGKP = xi.filter(x => x.Pozycja === 'GKP').length;
  const cntDEF = xi.filter(x => x.Pozycja === 'DEF').length;
  const cntMID = xi.filter(x => x.Pozycja === 'MID').length;
  const cntFWD = xi.filter(x => x.Pozycja === 'FWD').length;
  const totalCost = activePlayers.reduce((s, p) => s + p.Cena, 0);
  const xiXpts = xi.reduce((s, p) => s + p.xp, 0);
  const capTotal = xiXpts + (capPlayer ? capPlayer.xp : 0);
  const capLabel = capPlayer ? capPlayer.web_name : '—';

  // Łączna wariancja XI z Kapitanem (4x dla C + korelacja CS/GC graczy z tego samego klubu)
  let teamVarCap = 0.0;
  for (let i = 0; i < xi.length; i++) {{
    const pi = xi[i];
    const mi = (capPlayer && pi.player === capPlayer.player) ? 2.0 : 1.0;
    teamVarCap += (mi * mi) * (pi.v || 0);
    for (let j = i + 1; j < xi.length; j++) {{
      const pj = xi[j];
      if (pi.team_short === pj.team_short && (pi.cv || 0) > 0 && (pj.cv || 0) > 0) {{
        const mj = (capPlayer && pj.player === capPlayer.player) ? 2.0 : 1.0;
        teamVarCap += 2.0 * mi * mj * pi.cv * pj.cv;
      }}
    }}
  }}
  const teamSdCap = Math.sqrt(Math.max(0, teamVarCap));
  const teamRng = calcTeamRange(capTotal, teamSdCap);
  const rngTip = `Korytarz P20–P80 (60% typowych kolejek) z uwzględnieniem kapitana (×4 do wariancji) i korelacji czystych kont z tego samego klubu. Odchylenie std (σ): ±${{teamSdCap.toFixed(1)}} pkt.`;

  const clubCounts = {{}};
  activePlayers.forEach(p => {{ clubCounts[p.team_short] = (clubCounts[p.team_short] || 0) + 1; }});
  const overClubs = Object.entries(clubCounts).filter(([k, v]) => v > 3).map(([k, v]) => `${{k}}(${{v}})`);

  const okXI = xi.length === 11;
  const okForm = (cntGKP === 1 && cntDEF >= 3 && cntDEF <= 5 && cntMID >= 2 && cntMID <= 5 && cntFWD >= 1 && cntFWD <= 3);
  const okClubs = overClubs.length === 0;

  document.getElementById('lineupValidation').innerHTML = `
    <span class="${{okXI ? 'val-ok' : 'val-err'}}">${{okXI ? '✅' : '⚠️'}} Skład XI: ${{xi.length}}/11</span>
    <span class="${{okForm ? 'val-ok' : 'val-err'}}">${{okForm ? '✅' : '⚠️'}} Formacja: ${{cntGKP}}-${{cntDEF}}-${{cntMID}}-${{cntFWD}}</span>
    <span class="${{okClubs ? 'val-ok' : 'val-err'}}">${{okClubs ? '✅ Max 3 z klubu OK' : '❌ Limit 3 z klubu: ' + overClubs.join(', ')}}</span>
    <span>💰 Kadra: <b>£${{totalCost.toFixed(1)}}m</b></span>
    <span class="val-xpts">🎯 Prognoza XI (GW${{selectedLineupGw}}): ${{xiXpts.toFixed(1)}} pkt</span>
    <span class="val-cap">© z Kapitanem (${{escHtml(capLabel)}}): ${{capTotal.toFixed(1)}} pkt</span>
    <span class="val-rng" title="${{escHtml(rngTip)}}">📉 ${{teamRng.lo.toFixed(0)}} – 📈 ${{teamRng.hi.toFixed(0)}} pkt (σ ±${{teamSdCap.toFixed(1)}})</span>
  `;
}}

let repTargetPlayer = null;
let repOnly100 = false;

function getRepBank() {{
  const v = Number(planerState.bank);
  return Number.isFinite(v) ? Math.round(v * 10) / 10 : 0.0;
}}

function saveRepBank(val) {{
  planerState.bank = Math.round(val * 10) / 10;
  savePlanerState();
}}

function openReplacer(playerName) {{
  if (repTargetPlayer === playerName) {{
    closeReplacer();
    return;
  }}
  repTargetPlayer = playerName;
  renderPlaner();
  const card = document.getElementById('repCard');
  if (card) card.scrollIntoView({{ behavior: 'smooth', block: 'nearest' }});
}}

function closeReplacer() {{
  repTargetPlayer = null;
  renderPlaner();
}}

function adjustRepBank(delta) {{
  saveRepBank(getRepBank() + delta);
  renderReplacer();
}}

function setRepBank(val) {{
  const num = parseFloat(String(val).replace(',', '.'));
  saveRepBank(isNaN(num) ? 0.0 : num);
  renderReplacer();
}}

function resetRepBank() {{
  saveRepBank(0.0);
  renderReplacer();
}}

function toggleRepOnly100(checked) {{
  repOnly100 = !!checked;
  renderReplacer();
}}

function getWindowXpts(playerName, startGw, count) {{
  let sum = 0.0;
  for (let i = 0; i < count; i++) {{
    const gw = startGw + i;
    if (gw > 38) break;
    sum += getPlayerGwXptsObj(playerName, gw).t * Math.pow(GW_DECAY, i);
  }}
  return sum;
}}

function planReplaceTarget(newPlayer, startGw) {{
  if (!newPlayer) return;
  const sqRow = planerState.squad.find(r => r.player === repTargetPlayer);
  if (sqRow && !sqRow.outGw) sqRow.outGw = String(startGw);
  const already = planerState.targets.some(r => r.player === newPlayer);
  if (!already) {{
    planerState.targets.push({{ player: newPlayer, status: '', inGw: String(startGw) }});
  }}
  savePlanerState();
  renderPlaner();
  renderKokpit();
  if (typeof renderBuk === 'function') renderBuk();
  showToast(`🎯 Zaplanowano: ${{repTargetPlayer}} OUT → ${{newPlayer}} IN (GW${{startGw}})`);
}}

function executeReplaceInSquad(newPlayer) {{
  if (!newPlayer || !repTargetPlayer) return;
  const sqRow = planerState.squad.find(r => r.player === repTargetPlayer);
  if (!sqRow) return;
  const oldName = repTargetPlayer;
  const oldInfo = findExactPlayer(oldName);
  const newInfo = findExactPlayer(newPlayer);
  if (oldInfo && newInfo) {{
    const diff = newInfo.Cena - oldInfo.Cena;
    planerState.bank = Math.max(0.0, Math.round((getRepBank() - diff) * 10) / 10);
  }}
  sqRow.player = newPlayer;
  sqRow.outGw = '';
  planerState.targets = planerState.targets.filter(r => r.player !== newPlayer);
  sortSquadByPosition();
  lastPlacedPlayer = newPlayer;
  repTargetPlayer = null;
  savePlanerState();
  renderPlaner();
  renderKokpit();
  if (typeof renderBuk === 'function') renderBuk();
  showToast(`🔁 Podmieniono w składzie: ${{oldName}} → ${{newPlayer}} (Bank: £${{getRepBank().toFixed(1)}}m)`);
}}

function renderReplacer() {{
  const card = document.getElementById('repCard');
  if (!card) return;

  const repBank = getRepBank();

  if (!repTargetPlayer) {{
    const bankHint = repBank !== 0 ? ` · Zapisany bank: <b>£${{repBank.toFixed(1)}}m</b>` : '';
    card.innerHTML = `
      <div class="planer-card-hdr" style="border-bottom:none;">
        <span>🔄 PROPOZYCJE ZAMIENNIKÓW</span>
        <span style="font-weight:400; font-size:12px; color:#555;">Kliknij <b>🔄</b> przy zawodniku w Tabeli 1, aby zobaczyć propozycje na zamianę${{bankHint}}</span>
      </div>`;
    return;
  }}

  const sqRow = planerState.squad.find(r => r.player === repTargetPlayer);
  const sellInfo = findExactPlayer(repTargetPlayer);
  if (!sqRow || !sellInfo) {{
    repTargetPlayer = null;
    renderReplacer();
    return;
  }}

  const parsedOut = parseInt(sqRow.outGw, 10);
  const startGw = (!isNaN(parsedOut) && planerGWs.includes(parsedOut)) ? parsedOut : (planerGWs[0] || nextGwNum);
  const winGws = planerGWs.filter(g => g >= startGw).slice(0, 6);

  const sellX6 = getWindowXpts(sellInfo.player, startGw, winGws.length);
  const maxBudget = Math.max(3.8, Math.round((sellInfo.Cena + repBank) * 10) / 10);

  // Aktywna kadra na kolejkę startGw (bez sprzedawanego gracza) -> realny limit 3/klub i brak duplikatów
  const activeAtStart = getActivePlayersForGw(startGw).filter(p => p.player !== sellInfo.player);
  const activeSet = new Set(activeAtStart.map(p => p.player));
  const myTargetsSet = getMyTargetsSet();
  const clubCounts = {{}};
  activeAtStart.forEach(p => {{
    clubCounts[p.team_short] = (clubCounts[p.team_short] || 0) + 1;
  }});

  const minChance = repOnly100 ? 100 : 75;

  const cands = dataKokpit
    .filter(k => {{
      if (k.Pozycja !== sellInfo.Pozycja) return false;
      if (k.Zawodnik === sellInfo.player || activeSet.has(k.Zawodnik)) return false;
      if (k.status === 'u' || k.chance < minChance) return false;
      if (k.Cena > maxBudget + 0.001) return false;
      const cat = findExactPlayer(k.Zawodnik);
      const tShort = cat ? cat.team_short : '';
      if (tShort && (clubCounts[tShort] || 0) >= 3) return false;
      return true;
    }})
    .map(k => {{
      const cat = findExactPlayer(k.Zawodnik);
      const tShort = cat ? cat.team_short : k.Klub.slice(0, 3).toUpperCase();
      const x6 = getWindowXpts(k.Zawodnik, startGw, winGws.length);
      return {{
        player: k.Zawodnik, team_short: tShort, pos: k.Pozycja, price: k.Cena,
        status: k.status, chance: k.chance, news: k.news, is_pen: k.is_pen,
        xMins: k.xMins, eo: k.Posiadanie, trendCode: k.Trend_Code, trendIcon: k.Trend_Icon, xgiL5: k.xGI90_L5,
        x6, delta: x6 - sellX6, priceDiff: Math.round((k.Cena - sellInfo.Cena) * 10) / 10
      }};
    }})
    .sort((a, b) => b.x6 - a.x6 || a.price - b.price)
    .slice(0, 8);

  const gwHdrs = winGws.map(g => `<th class="xpts-hdr">GW${{g}}</th>`).join('');
  let rowsHtml = '';
  if (!cands.length) {{
    rowsHtml = `<tr><td colspan="${{10 + winGws.length}}" class="text-center" style="padding:16px; color:#666;">Brak zamienników na pozycji <b>${{sellInfo.Pozycja}}</b> do £${{maxBudget.toFixed(1)}}m (spróbuj dodać +0.5 lub +1.0 z banku${{repOnly100 ? ' albo odznacz „Tylko 100% zdrowi”' : ''}}).</td></tr>`;
  }} else {{
    cands.forEach((c, i) => {{
      const dot = statusDotHtml(c.status, c.chance, c.news);
      const pen = c.is_pen ? `<span class="tag-icon" title="1. wykonawca rzutów karnych">🎯</span>` : '';
      const trTag = (c.trendCode === 'UP' || c.trendCode === 'DOWN')
        ? `<span class="tag-icon" title="Forma L5: xGI90 = ${{Number(c.xgiL5 || 0).toFixed(2)}}">${{c.trendIcon}}</span>`
        : '';
      const diffTxt = c.priceDiff === 0 ? '±0.0' : (c.priceDiff < 0 ? `-${{Math.abs(c.priceDiff).toFixed(1)}}` : `+${{c.priceDiff.toFixed(1)}}`);
      const diffCls = c.priceDiff < 0 ? 'rep-diff-save' : (c.priceDiff > 0 ? 'rep-diff-add' : '');
      const xmCls = c.xMins < 70 ? 'min-warn' : '';
     const netFt = c.delta - FT_VALUE;
      const netHit = c.delta - HIT_COST;
      let deltaTxt = (c.delta >= 0 ? '+' : '') + c.delta.toFixed(1);
      let deltaCls = c.delta < -0.05 ? 'rep-delta-neg' : '';
      if (c.delta >= HIT_COST) {{
        deltaTxt = `+${{c.delta.toFixed(1)}} (Net -4: +${{netHit.toFixed(1)}})`;
        deltaCls = 'rep-delta-pos';
      }} else if (c.delta >= FT_VALUE) {{
        deltaTxt = `+${{c.delta.toFixed(1)}} (Net FT: +${{netFt.toFixed(1)}})`;
        deltaCls = 'rep-delta-pos';
      }} else if (c.delta > 0.05) {{
        deltaTxt = `+${{c.delta.toFixed(1)}} (< FT ${{FT_VALUE}})`;
      }}
      const fxCells = winGws.map(g => {{
        const fx = getPosFixture(c.team_short, c.pos, g);
        const xp = getPlayerGwXptsObj(c.player, g).t;
        return `<td class="${{xptsTierClass(xp)}}" title="${{escHtml(fx.text)}} · Prognoza: ${{xp.toFixed(2)}} xPts (FDR: ${{fx.fdr}})">${{xp.toFixed(1)}}</td>`;
      }}).join('');
      const inLbl = myTargetsSet.has(c.player) ? '✓ Cel IN' : '+ Cel IN';
      rowsHtml += `<tr>
        <td class="text-center">${{i + 1}}</td>
        <td class="text-left">${{dot}}<b>${{escHtml(c.player)}}</b>${{pen}}${{trTag}}</td>
        <td class="text-center"><b>${{c.team_short}}</b></td>
        <td>£${{c.price.toFixed(1)}}</td>
        <td class="text-center ${{diffCls}}">${{diffTxt}}</td>
        <td class="text-center ${{xmCls}}" title="Oczekiwane minuty bazowe (xMins)">${{c.xMins}}</td>
        <td>${{Number(c.eo || 0).toFixed(1)}}%</td>
        ${{fxCells}}
        <td class="xpts-cell" style="cursor:default; text-decoration:none;">${{c.x6.toFixed(1)}}</td>
        <td class="${{deltaCls}}">${{deltaTxt}}</td>
        <td class="text-center">
          <button class="act-btn" data-p="${{escHtml(c.player)}}" onclick="planReplaceTarget(this.dataset.p, ${{startGw}})" title="Dodaj do Celów IN i ustaw OUT w GW${{startGw}}">${{inLbl}}</button>
          <button class="act-btn primary" data-p="${{escHtml(c.player)}}" onclick="executeReplaceInSquad(this.dataset.p)" title="Podmień od razu w składzie">Podmień</button>
        </td>
      </tr>`;
    }});
  }}

  const bankSign = repBank >= 0 ? '+' : '';
  card.innerHTML = `
    <div class="planer-card-hdr">
      <span>🔄 Zamiennik za: <u>${{escHtml(sellInfo.player)}}</u> (${{sellInfo.team_short}} · ${{sellInfo.Pozycja}} · £${{sellInfo.Cena.toFixed(1)}}m · xPts ${{winGws.length}}GW: ${{sellX6.toFixed(1)}})</span>
      <button class="act-btn" onclick="closeReplacer()">✕ Zamknij</button>
    </div>
    <div class="rep-bar">
      <b>Bank (£):</b>
      <button class="act-btn" onclick="adjustRepBank(-0.5)">-0.5</button>
      <input class="rep-bank-in" type="number" step="0.1" value="${{repBank.toFixed(1)}}" onchange="setRepBank(this.value)">
      <button class="act-btn" onclick="adjustRepBank(0.5)">+0.5</button>
      <button class="act-btn" onclick="adjustRepBank(1.0)">+1.0</button>
      <button class="act-btn" onclick="adjustRepBank(2.0)">+2.0</button>
      ${{repBank !== 0 ? `<button class="act-btn danger" onclick="resetRepBank()">0.0</button>` : ''}}
      <span class="rep-budget-pill">Maks. cena: £${{maxBudget.toFixed(1)}}m (${{bankSign}}${{repBank.toFixed(1)}}m)</span>
      <label style="cursor:pointer; margin-left:6px;"><input type="checkbox" ${{repOnly100 ? 'checked' : ''}} onchange="toggleRepOnly100(this.checked)"> Tylko 100% zdrowi</label>
      <span style="margin-left:auto; font-size:11.5px; color:#555;">Start od GW${{startGw}} · kafelki = xPts (najedź po rywala) · limit 3/klub</span>
    </div>
    <div style="overflow-x:auto;">
      <table class="excel-table">
        <thead><tr>
          <th>#</th>
          <th>Proponowany zawodnik</th>
          <th>Klub</th>
          <th>Cena</th>
          <th>Różnica</th>
          <th title="Oczekiwane minuty bazowe">xM</th>
          <th title="Posiadanie w FPL (EO%)">EO%</th>
          ${{gwHdrs}}
          <th class="xpts-hdr">xPts ${{winGws.length}}GW</th>
          <th class="xpts-hdr">Zysk (Δ)</th>
          <th>Akcja</th>
        </tr></thead>
        <tbody>${{rowsHtml}}</tbody>
      </table>
    </div>`;
}}

function renderPlaner() {{
  renderPlanerMainTable();
  renderReplacer();
  renderLineupTables();
}}

renderPL();
initPlayersFilter();
renderPlayers();
renderFDR();
renderKokpit();
renderScanner();
// ============================================================================
// 7. SKANER BUK
// ============================================================================
function renderBuk() {{
  const q = normStr(document.getElementById('bSearch').value);
  const qAlt = q.replace(/dj/g, 'd');
  const minM = parseInt(document.getElementById('bMinMins').value, 10) || 90;
  const onlySetup = document.getElementById('bOnlySetup').checked;
  const showDef = document.getElementById('bShowDef').checked;
  const hideInj = document.getElementById('bHideInj').checked;

  const mySquadSet = getMySquadSet();
  const myTargetsSet = getMyTargetsSet();

  let rows = dataBuk.filter(r => {{
    if (!showDef && r.Pozycja === 'DEF') return false;
    if (r.Minuty < minM) return false;
    if (hideInj && (r.chance === 0 || r.status === 'u')) return false;
    if (onlySetup && r.Setup_Rank === 0) return false;
    if (q) {{
      const np = normStr(r.Zawodnik);
      const nk = normStr(r.Klub);
      if (!np.includes(q) && !np.includes(qAlt) && !nk.includes(q)) return false;
    }}
    return true;
  }});

  rows.sort((a, b) => {{
    const primary = cmpVal(a[bSort.col], b[bSort.col], bSort.asc);
    if (primary !== 0) return primary;
    return cmpVal(a.P_Goal, b.P_Goal, false) || cmpVal(a.Def_90, b.Def_90, false);
  }});

  const fireCnt = rows.filter(r => r.Setup_Rank === 2).length;
  const nearCnt = rows.filter(r => r.Setup_Rank === 1).length;
  document.getElementById('bCount').innerText = `Wyniki: ${{rows.length}} (🔥 ${{fireCnt}} · ⚡ ${{nearCnt}})`;

  const cols = [
    {{ k: 'Zawodnik', lbl: 'Zawodnik', cls: 'text-left sticky-col', isPlayer: true }},
    {{ k: 'Klub', lbl: 'Klub', cls: 'text-left' }},
    {{ k: 'Pozycja', lbl: 'Poz', cls: 'text-center' }},
    {{ k: 'Mecz', lbl: `Mecz (GW${{nextGwNum}})`, isFix: true }},
    {{ k: 'Minuty', lbl: 'Min' }},
    {{ k: 'Min_L5', lbl: 'Min L5', thCls: 'l5-hdr', isMinL5: true }},
    {{ k: 'xG_L5', lbl: 'xG L5', thCls: 'l5-hdr', cls: 'l5-col', fmt: v => Number(v).toFixed(2) }},
    {{ k: 'xG', lbl: 'xG', fmt: v => Number(v).toFixed(2) }},
    {{ k: 'G', lbl: 'Gole' }},
    {{ k: 'xG90', lbl: 'xG/90', fmt: v => Number(v).toFixed(2) }},
    {{ k: 'Def_90', lbl: 'Niedobór/90', isDef90: true, tip: 'B_DEF90' }},
    {{ k: 'Def_Tot', lbl: 'Niedobór (sez.)', isDefTot: true, tip: 'B_DEFTOT' }},
    {{ k: 'xGC_Opp', lbl: 'xGC Rywala', isXgc: true, tip: 'B_XGC' }},
    {{ k: 'PPDA_Opp', lbl: 'PPDA Rywala', isPpda: true, tip: 'B_PPDA' }},
    {{ k: 'P_Goal', lbl: 'Szansa na gola', thCls: 'xpts-hdr', isPGoal: true, tip: 'B_PGOAL' }},
    {{ k: 'Fair_Odds', lbl: 'Kurs fair', thCls: 'xpts-hdr', isOdds: true, tip: 'B_ODDS' }},
    {{ k: 'Setup_Rank', lbl: 'Setup BUK', isSetup: true, tip: 'B_SETUP' }}
  ];

  let html = '<thead><tr><th>#</th>' + cols.map(c => {{
    const sticky = c.k === 'Zawodnik' ? 'sticky-col' : '';
    const extraTh = c.thCls || '';
    return `<th class="${{sticky}} ${{extraTh}}" onclick="sortBuk('${{c.k}}')">${{c.lbl}}${{tipIcon(c.tip)}} ${{bSort.col===c.k ? (bSort.asc?'▲':'▼') : ''}}</th>`;
  }}).join('') + '</tr></thead><tbody>';

  if (!rows.length) {{
    html += `<tr><td colspan="${{cols.length + 1}}" class="text-center" style="padding:18px; color:#666;">Brak zawodników spełniających wybrane filtry (spróbuj odznaczyć „Tylko 🔥 / ⚡” lub zmniejszyć Min. minuty).</td></tr>`;
  }} else {{
    rows.forEach((r, idx) => {{
      html += `<tr><td class="text-center">${{idx + 1}}</td>`;
      cols.forEach(c => {{
        if (c.isPlayer) {{
          const dot = statusDotHtml(r.status, r.chance, r.news);
          const mine = mySquadSet.has(r.Zawodnik) ? `<span class="tag-icon" title="W Twoim składzie w Planerze">👕</span>` : '';
          const penTag = r.is_pen ? `<span class="tag-icon" title="1. wykonawca rzutów karnych (FPL API)">🎯</span>` : '';
          const inBtn = (!mySquadSet.has(r.Zawodnik) && !myTargetsSet.has(r.Zawodnik))
            ? `<button class="btn-mini-in" data-p="${{escHtml(r.Zawodnik)}}" title="Dodaj do Celów IN w Planerze" onclick="event.stopPropagation(); addTargetFromKokpit(this.dataset.p); renderBuk();">+</button>`
            : '';
          html += `<td class="${{c.cls}}">${{dot}}${{escHtml(r.Zawodnik)}}${{mine}}${{penTag}}${{inBtn}}</td>`;
        }} else if (c.isFix) {{
          html += `<td class="fdr-${{r.FDR_Atk}}">${{escHtml(r.Mecz)}}</td>`;
        }} else if (c.isMinL5) {{
          const cls = r.Min_L5 < 175 ? 'min-warn' : 'l5-col';
          html += `<td class="${{cls}}">${{r.Min_L5}}</td>`;
        }} else if (c.isDef90) {{
          const cls = r.Def_90 >= 0.25 ? 'buk-fire' : (r.Def_90 >= 0.15 ? 'buk-pos' : (r.Def_90 < 0 ? 'buk-neg' : ''));
          const sign = r.Def_90 > 0 ? '+' : '';
          html += `<td class="${{cls}}" style="text-align:right !important;">${{sign}}${{Number(r.Def_90).toFixed(2)}}</td>`;
        }} else if (c.isDefTot) {{
          const cls = r.Def_Tot >= 1.5 ? 'buk-pos' : (r.Def_Tot < 0 ? 'buk-neg' : '');
          const sign = r.Def_Tot > 0 ? '+' : '';
          html += `<td class="${{cls}}">${{sign}}${{Number(r.Def_Tot).toFixed(2)}}</td>`;
        }} else if (c.isXgc) {{
          const cls = r.xGC_Opp > medXgc ? 'buk-pos' : '';
          html += `<td class="${{cls}}">${{Number(r.xGC_Opp).toFixed(2)}}</td>`;
        }} else if (c.isPpda) {{
          const cls = (r.PPDA_Opp > 0 && r.PPDA_Opp < medPpda) ? 'buk-pos' : '';
          html += `<td class="${{cls}}">${{r.PPDA_Opp > 0 ? Number(r.PPDA_Opp).toFixed(2) : '—'}}</td>`;
        }} else if (c.isPGoal) {{
          html += `<td class="buk-odds">${{Number(r.P_Goal).toFixed(1)}}%</td>`;
        }} else if (c.isOdds) {{
          html += `<td class="buk-odds">${{r.Fair_Odds > 0 ? Number(r.Fair_Odds).toFixed(2) : '—'}}</td>`;
        }} else if (c.isSetup) {{
          const cls = r.Setup_Rank === 2 ? 'buk-fire' : (r.Setup_Rank === 1 ? 'buk-near' : 'text-left');
          html += `<td class="${{cls}}">${{r.Setup || '—'}}</td>`;
        }} else {{
          const val = c.fmt ? c.fmt(r[c.k]) : r[c.k];
          html += `<td class="${{c.cls || ''}}">${{escHtml(val)}}</td>`;
        }}
      }});
      html += '</tr>';
    }});
  }}
  document.getElementById('tbl-buk').innerHTML = html + '</tbody>';
}}
function sortBuk(c) {{ bSort = {{ col: c, asc: bSort.col === c ? !bSort.asc : (c === 'Fair_Odds' || c === 'PPDA_Opp') }}; renderBuk(); }}

renderPlaner();
renderBuk();
</script>
</body>
</html>
"""

with open("index.html", "w", encoding="utf-8") as f:
    f.write(html_app)

print("GOTOWE! Wygenerowano świeży plik index.html z silnikiem xPts.")
