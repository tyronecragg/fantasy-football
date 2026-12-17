# Starting lineups — sweep log (current season, GW13 onward)

Running record of every lineup research pass and edit to `inputs/starting_lineups.csv` (newest at the bottom).
Rules for setting the numbers: `inputs/curation_sources.md`. Older sweeps: `docs/archive/` (GW4-6 files, GW6-8 justifications, GW7-12 log).

## GW13 VERY EARLY sweep — Mon 30 Nov 2026 (midweek GW; deadline Tue 1 Dec)

Sources: **RotoWire GW13 predicted XIs (all 10) = the only GW13 XI source** — FFS and FFP still showed GW12 (27 Nov).
Plus FPL flags (30 Nov), GW12 team sheets (context, not veto), FFS GW12 notes + Scout Notes (29 Nov), news on Bobb / Le Fée / Rice.
Moderate moves only; re-check when FFS/FFP update (expected Mon night / Tue morning).

- **Bans (F1 0):** Kluivert, Boscagli, Bogle, Maguire (5 yellows, back GW14); **Meunier** red, to 20 Dec → F1–F3 0.
  Disasi ineligible v parent club Chelsea → F1 0.
- **Injuries:** **Bobb** groin, Arbeloa 'few weeks… not this year', earliest 2 Jan → F1–F7 0, F8 .25; Gonzalo García takes the role (F1 .80, F2–F7 .75).
  **Le Fée** knee 'does not look minor', no diagnosis → F1–F4 0, ramp .25–.60 F5–F8 (revisit on scan). **Rice** dead leg, FPL 75%, 'matter of days', RW starts him → .70 (Merino .25).
  Vušković (off 43', 75%) .55, Dunk (75%) .45 → Svoboda .60 (started GW12), Struijk .45. Wilson knock .40 → Schade .85. Yarmoliuk 'close-ish' .45.
- **Mbeumo** benched GW12 (Pochettino: 'assessing', rotation; wingers must hold width), on at HT with 6 chances; RW starts him → F1 .70, F2–F8 .85. Cunha .65.
- **Raya** started GW12, flag gone → 1.0 all weeks; Kepa 0.
- **Midweek rotation (RW):** Liverpool (Tsimikas .40, Nyoni .45, Munoz .40; Kerkez/Mac Allister .60, Araujo .75), Man City (Kovačić .30, Foden .55, Dias .85, Ndiaye .75, Enzo .60).
- **GW12-shape carry-overs:** Hull (Norton-Cuffy, Egan, Sorba Thomas up; Coyle 0' → .45), Newcastle (Ramsey/Elanga up), Forest (Igor Jesus .55 / Ndoye .55), Spurs (Senesi .50 / van Hecke .70).
Backup: scratchpad `sl_before_gw13_early.csv`; sets `gw13_sets1.py`.
- Saliba 0' again in GW12 → ramp pushed back a week (F1 .05 … F7 .52); Konsa mirrors (F1 .95).

## GW13 EARLY DETAILED sweep — Mon 30 Nov 2026 (~22:00 SAST; deadline Tue 1 Dec ~20:30 SAST)
**Sources:**
- FFS (all 20 teams, updated Mon 30), FFP (updated 30 Nov) and RotoWire, all GW13.
- Two evidence agents:
  - Outlet XIs: Sports Mole, SI, Stats Zone, Racing Post, Evening Standard, Khel Now, Brit Brief, Mr Fixit, Footy Accumulators, Andy's Bet Club, Aston Villa News.
  - Monday news: FFS Monday live updates; Lampard, O'Neil, Andrews, Farke, Glasner, Frank, Le Bris, Pochettino, Hürzeler; Arteta/Maresca weekend quotes.
- FPL flags (pm): Le Fée → injured, back 13 Dec; Mazraoui ill 50%; Coyle 75%; Alderete 75%.
- Rejected as stale: an arsenal.com "four changes for Brentford" article. Search ranked it as current, but it is from 12 Feb 2026.

Method: F1 tallied across 5–9 XIs per team; FFS/RotoWire weighted over FFP and the lower-trust outlets.

**Your squad:**
- Mbeumo F1 .70 → .95 (in all 9 XIs).
- Kostoulas .55 → .80 (5/5, though Rutter started GW11–12); Rutter .20.
- **Barcola 1.0 → .67.** In 5 of 8 XIs; on 4 bookings with Chelsea next, and SI, the ES-style piece and FFS rest him.
- Konsa .95 (6/7). Saliba is FFS-only with 0 competitive minutes, so .05 under the first-minutes rule.
- Unchanged: Gabriel, Muharemović, Ajer, De Cuyper, Palmer, Rogers, Tavernier, Jackson, Isak, Donnarumma, Verbruggen.

**Other F1 calls:**
- **Arsenal:**
  - Defence: White .55 / Timber .45; Calafiori .55 / Hincapié .45 (fit, 45' GW12; later weeks .10 / .90).
  - Midfield: Lewis-Skelly .70, Rice .65 (75%), Bruno .55, Merino .10.
  - Attack: Eze .55 / Tzolis .45, Havertz .85, Madueke 1.0.
- **Villa:** Cash .75 / AWB .20; Torres .70 / Mings .30; Goretzka .58 / Gomes .42; Alysson .50 / Mbaye .35 / Buendía .15.
- **Bournemouth:** Scott .75, Kroupi .80, Christie .35.
- **Brentford:** Sangaré .95, Anthony .95, Ouattara 1.0, Schade .90; Damsgaard .55 / Jensen .40; Wilson .15 (knock), Yarmoliuk .10 ("fallen a little short").
- **Brighton:**
  - Defence: Struijk .90, Svoboda .80, Kadıoğlu .85, Costinha .70, Hadjam .20, Dunk .20 (hip).
  - **Vušković .05** (ankle "full of blood… doesn't look great"); later weeks .45 / .65 / .80 and then 1.0, with Dunk, Struijk and Svoboda taking the slack.
  - Chema .90, Gómez .90, Minteh .35.
- **Chelsea:** Emegha .90, Chavarría 1.0, Caicedo 1.0, Lavia .85 / Henderson .30, Acheampong .75, Fofana .65, Palestra .40, Neto .85 / Estêvão .15.
- **Coventry:** Cherif .90, B. Thomas .95, Mfuni .80 / Dasilva .30, Grimes .80, Yirenkyi .15 ("OK" but in 0 of 6 XIs).
- **Palace:** Mateta .80 (back from ban), Pino .90, Canvot .85, McNeil .75, Khalaili .50 / Mingueza .50.
- **Everton:** O'Brien, Keane, Branthwaite and Mykolenko all 1.0 (Tarkowski banned; FPL "until 13 Dec", so out through GW14); Hackney .55 / Armstrong .45; Grealish .60, Röhl / George / Dibling .40.
- **Fulham:** Castagne .55 / Tete .45; Robinson .75 / Sessegnon .35; Gonzalo .95, Muniz .90.
- **Hull:** Egan .90, Giles .65, Crooks .65, N-Cuffy .55, Stroud .55, Gourna-Douath .55, Sorba .45, Coyle .35 (precaution), Cho .30.
- **Ipswich:** Fatawu .80 (later weeks .60, started GW12), Emersonn .80, Palacios .85, Maeda .50.
- **Leeds:** back three Rodon .95 / Elvedi 1.0 / Muharemović (all 6 XIs); Gudmundsson and Tanaka .85; Longstaff .70, Okafor .75; Aaronson and Stach .30 each, Bard and Nmecha .10 (FFS rotation).
- **Liverpool:** Araujo .95; Tsimikas .50 / Kerkez .50; Nyoni .55 / Mac Allister .50; Ngumoha .65, V. Muñoz .63, Barcola .67.
- **Man City:**
  - Defence: Dias .90, Guéhi .85, Gvardiol .80, Nunes .70, Khusanov .55, O'Reilly .15.
  - Midfield and attack: Anderson 1.0, Enzo .70, Bouaddi .45, Kovačić .25; Doku .90, Ndiaye .75, Cherki .50 (dropped by Maresca for discipline, back in training), Foden .45.
- **Man Utd:** Cunha .90, Shaw .85, Dalot .85, Yoro .90, Martínez .75, De Ligt .40, Dorgu .45, Lacey .25, Zirkzee .20, Amad .20, Mazraoui .20.
- **Newcastle:** Livramento .70 (later weeks .55) / Dedic .30 (.45); Burn 1.0, Thiaw .95; Miley and Ramsey .85; Osula .90 / Wissa .60; Elanga .60, Willock .50, Murphy .40.
- **Forest:** 10 names unanimous; Igor Jesus .69 / Ndoye .38.
- **Spurs** (Thursday game): van de Ven .50 / Senesi .47; Udogie .50 / Robertson .50; Williams-Barnett .65, Maddison .65, Gallagher and Marmoush .35.
- **Sunderland:** Isidor .90 (FFS Tutierov .10), Rigg .85, Angulo .80, Talbi .75, Danso .30, Alderete 0 (out).
  - **Le Fée** ramp brought forward: Sky "around two weeks… muscle", FPL back 13 Dec → F3 .20, F4 .45, F5 .55, F6–F8 .60.

**Checks:** F1 = 11.00 for every team; F2–F8 within 11.00–11.05; 0 FPL-cap breaches. Backup: scratchpad `sl_before_gw13_early2.csv`; sets in `gw13_sets2.py`.

**Still to do (Tue 1 Dec, before the deadline):**
- Pressers: Maresca (~10:30 GMT), Alonso (João Pedro update), Iraola (Barcola / Isak rest?), Hürzeler (Vušković scan, striker), Arteta's staff (Rice), Jaissle, Rose, Jakirović, Moyes, Emery.
- Re-read FFS, FFP and RotoWire; freeze the ledger.

### 2026-11-30 (Mon, late) — Kostoulas later weeks aligned (Tyrone)
Kostoulas F2–F8 .90 → **.80**, Rutter F2–F8 ~.08 → **.20**. The old .90 was left over from after GW11, when Rutter had started only once, and was never revisited after Rutter's second start in GW12. The 80/20 hedge comes from those recent Rutter starts, which don't fade by next week, so the later weeks now match GW13. Minteh trimmed ~.02–.03 to keep Brighton F2–F8 at 11.04 (F1 unchanged, 11.00). Tuesday's Hürzeler presser moves all weeks together.

## GW13 MID sweep — Tue 1 Dec 2026 (~10:30 SAST; deadline 20:30 SAST)
**Sources:**
- FFS: 8 teams re-dated Tue 1 Dec. Lineup changes at COV (Hamer, Mfuni), LEE (Longstaff for Nmecha), SUN (Méthalie for Reinildo, "to give Reinildo a rest") and TOT (Gray, Robertson, Kulusevski, Marmoush). CRY, FUL, IPS and NFO unchanged.
- FFP (all 30 Nov) and RotoWire: unchanged since Monday night.
- FPL flags: no change (Tomiyasu re-dated only).
- Evidence agent: Sports Mole XIs (LIV updated 1 Dec 04:07, plus BHA, CHE, MUN, City, AVL/EVE, NEW, HUL/NFO, COV/IPS, SUN, BRE); The False 9 (LIV 1 Dec 07:50); PL News Now (BHA 30 Nov, CHE 1 Dec); Monday pressers (Pochettino, Farke, Glasner, Le Bris, Frank, Lampard, O'Neil).
- Not yet held: Iraola (13:30 UK), Alonso, Hürzeler, Arteta/staff, De Zerbi. No Vušković scan news, nothing on a Barcola rest.

**Your squad:**
- Kostoulas .80 → **.85** in all weeks, Rutter .15. Sports Mole and PL News Now both start him; PLNN benches Rutter ("Albion failed to score in both" of his starts).
- Barcola .67 → **.70**. Sports Mole and The False 9 both start him; neither mentions the booking risk.
- Konsa .95 → **.90**, Saliba .10. FFS notes Arteta "pledged him minutes this week".
- Rice stays .65: Sports Mole/The Sun say he's "hopeful", to be assessed at Tuesday training; FPL 75%.
- Mbeumo .95 (Sports Mole: expected back with Cunha); everyone else unchanged.

**Other calls:**
- **Spurs** (Thu game): Kudus .80, Porro .75, Solanke .75, Marmoush .50, Robertson .60 / Udogie .40, Gray .30, Maddison .50, Gallagher .40.
  - Kulusevski 0 → .30 (later weeks .35). He came off the bench in GW12, so the first-minutes rule is met, and FFS says "may be able to play 45–60 minutes".
- **Coventry** (tonight): Hamer .30, Grimes .65 (no Grimes injury found; RotoWire and Sports Mole start him), Dasilva .25.
- **Sunderland:** Reinildo .75 / Méthalie .25.
- **Leeds:** Longstaff .80.
- **Liverpool:** Kerkez .55 / Tsimikas .45 (Sports Mole, The False 9 and FFP have Kerkez).
- Brentford: Thiago's ban confirmed (last of three) and already 0.

**Checks:** F1 = 11.00 for every team, F2–F8 within [11, 11.05], 0 breaches. Backup at scratchpad `sl_before_gw13_mid.csv`; sets in `gw13_sets3.py`.

**Still to do before the deadline:** pressers from Iraola (Barcola, Isak, Gravenberch), Alonso (João Pedro), Hürzeler (Vušković, Kostoulas/Rutter, Dunk), Arsenal (Rice, Saliba) and De Zerbi (Spurs rotation); FFS/FFP Tuesday updates; freeze the ledger.

## GW13 FINAL sweep — Tue 1 Dec 2026 (~16:45 SAST; deadline 20:30 SAST)
**Sources:**
- Pressers: Hürzeler (09:00), Maresca (09:30), Arteta, Alonso and Iraola (13:30), Rose, Andrews, Jaissle, Jakirović, Moyes; Emery via avfc.co.uk. De Zerbi and Arbeloa speak after the deadline.
- RotoWire changed IPS, MCI, CHE, CRY, BHA and FUL since Monday. FFS re-dated BOU (Diakité for Smith). FFP unchanged since 30 Nov.
- Outlet XIs: The False 9 (ARS, CHE, MCI, BHA, LIV, HUL, NFO), SI (ARS, LEE, SUN), Stats Zone (TOT, 1 Dec 14:45), AVillaFan, VAVEL.
- FPL flags: Dunk out (unknown return); O'Riley 50%; Gravenberch, Nørgaard, Fernandez-Pardo and Anselmino injured; Coyle cleared; Wilson back 5 Dec.

**Your squad:**
- **Kostoulas F1 .85 → .75, GW14 .85 → .25, GW15+ .55** (Rutter .25 / .75 / .40).
  - Hürzeler on why he didn't start Sunday: "Because of his status it's not possible that he can play two games in a row". Also: "Babis is still a very young player… my responsibility to protect him"; "some things going on in the background".
  - He started Craiova (Thu), then came off the bench Sunday (23'), as in GW11. So he's fresh for Wednesday, but Saturday (GW14) is his second game in four days.
  - FFS, FFP, RotoWire, Sports Mole and PLNN still start him on Wednesday; only The False 9 has Rutter.
- **Barcola F1 .70 → .60, GW14 → .90.**
  - Iraola: "Definitely we will need more than 12, 13, 14 players because it's mandatory for everyone", and Barcola is "physically playing more than probably he used to play at PSG".
  - He's one booking from a ban (Chelsea GW14). Mac Allister's GW14 goes to .93 for the same reason.
- Konsa .90 (The False 9 and SI both start him). Mbeumo .95, Isak 1.0, Muharemović 1.0 (SI flags Rodon's return as a risk but still starts him). Everyone else unchanged.

**Other calls:**
- **Brighton:**
  - Dunk 0 ("won't be available"; minor hip, next chance "over the weekend"); GW14–16 .50 / .65 / .65.
  - Vušković .25 (FPL 75%; club says "minor ankle"; Hürzeler "Hopefully, the ankles for Mats and Luka are fine"; RotoWire starts him, The False 9 has him "bench at best"); GW14–16 .60 / .75 / .85.
  - Struijk .90, Svoboda .85, Wieffer .10.
- **Arsenal:** Rice .50 (Arteta: "not certain… a matter of hours, over days"; The False 9 benches him), Bruno .65, Merino .15. Timber .55 / White .45 (The False 9 and SI).
- **Man City:** Cherki .35 (Maresca: "The ones that are not 100%… they are not going to play"; RotoWire and The False 9 bench him), Enzo .80.
- **Villa:** avfc.co.uk says "expected to name an unchanged side" (GW12 had Harwood-Bellis at RB, plus Gomes and Alysson); Sports Mole has Cash back. THB .40, Cash .50, AWB .10; Gomes .55 / Goretzka .45; Alysson .60, Mbaye .25.
- **Bournemouth:** Smith .80 / Diakité .20 (Rose: "Some knocks, some illness"); Kroupi .85 ("Junior… has to continue").
- **Brentford:** Wilson 0 ("Callum's not going to make the game"), Yarmoliuk .15.
- **Hull:** Coyle .65 / Norton-Cuffy .35 (Coyle back from a quad issue).
- **Newcastle:** Livramento .50 / Dedic .50 (Jaissle: "With Tino, we need to be smart with his load management").
- **Fulham:** Gonzalo .70 / R. Sessegnon .60 (FFS and RotoWire).
- Gravenberch F3 → 0 and Nørgaard F2–F3 → 0 (no return date, so no ramp before F4).
- Spurs kept at the mid-sweep values (no presser; Stats Zone's conventional XI vs FFS's rotated one).

**Checks:** F1 = 11.00 everywhere, F2–F8 within [11, 11.05], 0 cap breaches. Backups at scratchpad `sl_before_gw13_final.csv` / `_final2.csv`; sets in `gw13_sets4.py`.

**Ledger frozen** (GW13): FFS, FantasyFootballPundit and RotoWire from `inputs/source_history/gw13_external.csv` (RotoWire still "Predicted"); Curated via --seed-ours. "Murphy" (Newcastle) fixed to Jacob Murphy.

### GW13 final cross-check — Tue 1 Dec (~17:30 SAST)
Re-ran the 3-source tally against the file after the final sweep. Every remaining gap is explained by outlet XIs or press-conference quotes, apart from four teams where today's RotoWire changes or quotes justified a move:
- **Chelsea:** Barco .05 → .30 (RotoWire switched to him today; FFS also has him, with Caicedo at CB), Henderson .20, Fofana .55 (Alonso: "the things that we have spoken we keep them private").
- **Palace:** Lerma .15 → .40 (RotoWire today, plus FFS; started GW12), Q. Timber .80, Khalaili .60 / Mingueza .40 (Khalaili in all 3 sources).
- **Man City:** Khusanov .55 → .65 (all 3 sources + The False 9), Dias .80.
- **Brentford:** Jensen .50 / Damsgaard .47 (all 3 sources have Jensen; Damsgaard started GW11–12, and Sports Mole has him).

**Checks:** nobody at F1 ≥ .9 appears in fewer than 2 sources. Every player in all 3 sources at < .6 has a named reason (Rice, Eze/Tzolis, Villa's "unchanged side", Cash, Jensen/Damsgaard, Khalaili/Mingueza, Khusanov). F1 = 11.00 for every team, F2–F8 within [11, 11.05], 0 cap breaches. Backup at scratchpad `sl_before_gw13_final3.csv`.

### GW13 late check — Tue 1 Dec (~19:05 SAST)
- **FFS re-dated Liverpool after Iraola's presser:** Isak, Barcola and Mac Allister rested, with Koumas up front. No injury news on Isak (FFS blog: only Gakpo and Gravenberch out); FFS is the lone dissent (RotoWire, FFP 80, Sports Mole and The False 9 all start him).
  - Isak 1.0 → **.80**, Koumas .20, Barcola .60 → **.50**, Mac Allister .40, Nyoni .65.
- **FFS Villa:** Cash, Mings, Gomes and Alysson → Cash .60, THB .30, Mings .40, Torres .60.
- **FFS Brentford:** Yarmoliuk for Sangaré → Yarmoliuk .35, Sangaré .75.
- **FPL:** O'Riley → injured (already 0); Tomiyasu 25% (0). RotoWire unchanged.
- Ledger FFS rows for LIV/AVL/BRE re-captured, and Curated re-seeded. Checks: F1 = 11, F2–F8 in range, 0 breaches. Backup at scratchpad `sl_before_gw13_late.csv`.
- **19:30 SAST:** FFS re-dated BHA (Vušković in for Svoboda; RotoWire also starts him) → Vušković .50, Struijk .80, Svoboda .70. MUN Dorgu for Lacey → Dorgu .55, Lacey .20. EVE Dibling for Johnson (no change: Dibling already .40). ARS re-dated, same XI. FPL flags unchanged. Ledger FFS rows re-captured, Curated re-seeded. Backup `sl_before_gw13_late2.csv`.
- **19:45 SAST:** FFS re-dated CHE (Acheampong + Barco in, Caicedo to midfield, Lavia out) → Lavia .65, Barco .45, Acheampong .85, Fofana .45, Henderson .15. FPL flags unchanged. Ledger re-captured. Backup `sl_before_gw13_late3.csv`.
- **20:15 SAST:** FFS re-dated HUL (Sorba Thomas for Giles → .55 / .50) and MCI (Bouaddi + Doku for Kovačić + Foden → Bouaddi .55, Doku .95, Foden .35, Kovačić .15). FPL flags unchanged. Ledger re-captured. Backup `sl_before_gw13_late4.csv`.

## GW14 FINAL sweep — Sat 5 Dec 2026 (~04:00 SAST; deadline 13:00 SAST)
Rolled to GW14 at 00:50 (`roll_gameweek.py --gw 14`), so F1 started as the old GW14 forecast. **F1 rebuilt for all 20 teams.** Sources: FFS (all teams dated Fri 4 Dec), FantasyFootballPundit (4 Dec; Arsenal and Bournemouth 3 Dec), RotoWire "Predicted", plus two evidence agents (Sports Mole, The False 9, SI, Last Word on Sports, club sites, FFS Thu/Fri press conference notes). FPL flags snapshot: `gw14_flags_5dec_am.csv`.

**Your squad:**
- **Delap F1 0.** Suspended after his fifth yellow at Hull; FPL "Suspended until 13 Dec". Forest play GW15 on 13 Dec, so F2 stays .95.
- **Mbeumo .91.** In all 7 predicted XIs found. Pochettino on benching him and Cunha: "All the players we have available are going to have the possibility to play… When they do, they need to show that we were wrong."
- **Barcola 1.0, F2 .90; Mac Allister .95, F2 .93.** Both were rested midweek and are in every XI. Both are a yellow away from a ban (club site), so GW15 is shaded.
- Isak 1.0, van Dijk 1.0, Palmer 1.0, Rogers .95 (only The False 9 drops him, and that was before the press conference; Alonso: "very happy with them"), Muharemović 1.0, Ajer 1.0, Gabriel 1.0, De Cuyper 1.0, Tavernier .95 (illness benching midweek), Jackson .9 (Emery: "patience… especially with Brian Madjo").

**Ruled out:**
- **McAtee F1–F5 0, F6–F8 .30/.60/.85.** Glasner: "will miss around four weeks"; FPL return date 2 Jan. Ndoye takes his place, at .90 in F2–F5.
- **Palacios F1–F3 0, then .30/.60/.85.** O'Neil: "he'll miss a few games"; FPL gives no return date. Florentino covers at .92/.85/.85/.65/.40.
- **Dunk F1–F3 0, then .40/.55/.65.** Hürzeler: "won't be available"; out for "weeks"; no FPL return date. Struijk and Svoboda pick up GW15–16.
- **Mitoma F1–F3 0** (no return date); Minteh .40 in GW15–16.
- Also 0: McBurnie (banned), Guessand (can't face his parent club Villa), Tarkowski (last game of his ban), Gakpo (Iraola nodded that he's out), D. James (F1–F3), Stroud .05 (MRI, FPL 25%).

**Contested calls:**
- **Arsenal:** Konsa .70 / Saliba .35 / White .15. All 3 sources have Konsa; Sports Mole has White, Saliba and Hincapié; Arteta on Konsa at right-back: "he could". Timber .80, Calafiori .85, Rice .95, Bruno .70, Eze .65 / Tzolis .35.
- **Villa:** Kamara .65 / Harwood-Bellis .30 (Emery: "I'm expecting him… to be available"; The False 9 picks Harwood-Bellis). Pau .70 / Mings .30. Alysson .45 / Buendía .50.
- **Bournemouth:** Smith .70 / Diakité .30. Scott .50 / Christie .50. Kluivert .85.
- **Brentford:** Thiago 1.0 (back from his ban). Jensen .60, Damsgaard .50 (in both Sports Mole and The False 9), Yarmolyuk .55, Sangaré .35. Schade .65 / Anthony .45.
- **Brighton:**
  - Rutter .75 / Kostoulas .25. FFS, RotoWire and Sports Mole start Rutter ("it's the latter's turn"); FFP and The False 9 start Kostoulas. Hürzeler: Kostoulas "had some small issues the last weeks".
  - Struijk .60 / Svoboda .40. Costinha .55 / Kadioglu .45.
- **Chelsea:** Estêvão .70 (Alonso: "Este feels ready that he can play every game"), Emegha .55, Neto .80, Henderson .60, Fofana .30, Acheampong .95.
- **Palace:** Mitchell .25 (FPL 75%, not seen in the travel video), Mateta .55 / Strand Larsen .45.
- **Everton:** Keane .70, O'Brien .50, Dibling .65.
- **Fulham:** Arbeloa: "we will need some players, some new players for Sunday", so every regular is shaded to .80–.95. Tete .55 / Castagne .45, Muniz .70 / Gonzalo .55.
- **Hull** (Jakirović: "we will rotate 100%"): Cho .75 / Ansah .30, Coyle .70, Giles .65, Mendy .55.
- **Leeds:** Gudmundsson .45 (Farke: "50-50", late decision) / Bard .45, Bogle .90.
- **Ipswich:** Maeda .55, Flemming .60, Emersonn .40, Fatawu .45 / Clarke .50.
- **Liverpool:** Ngumoha .75, Araujo .85 / Frimpong .12.
- **Man City:** Semenyo .45 (Maresca: "hopefully we can give him chances as a striker"), Foden .55, Ndiaye .80, Anderson .50, O'Reilly .40.
- **Man Utd:** Cunha .65 (in all 4 extra XIs and FFP), Zirkzee .70, Dorgu .35, Shaw .65, Dalot .85.
- **Forest:** Igor Jesus .90, Wood .55 / Ndoye .50, Milenkovic .60 / Diomande .40 (Glasner: "Nikola will be back").
- **Newcastle:** Livramento .80 / Dedić .20.
- **Sunderland:** Mukiele .70 (FPL 75%), Talbi .55 / Angulo .45.
- **Spurs:** Porro .70 / Gray .30, Bentancur .70, Maddison .85 (De Zerbi: "Maddison feels good, I think he can play").

**Checks:** F1 = 11.00 everywhere; F2–F8 within [11, 11.05]; 0 cap breaches. Every remaining gap against the 3-source tally is explained by Sports Mole, The False 9 or a press-conference quote. Backup at scratchpad `sl_before_gw14_final.csv`; sets in `gw14_sets1-3.py`.

**Ledger:**
- GW13 scored: Curated 85.0%, FFS 83.6%, FFP 80.9%, RotoWire 78.6%.
- GW14 frozen: externals from `inputs/source_history/gw14_external.csv` (Pickford and George fixed to full names); Curated via `--seed-ours`.

## GW15 INITIAL sweep — Fri 11 Dec 2026

**Inputs:** FFS (Thu 10 Dec, no news text yet), FFP (10 Dec, with GW14 minutes), RotoWire (Predicted), FPL flags 11 Dec ~12:30 SAST; evidence agents (Sports Mole, The False 9, The Analyst, Hayters, FFS live blog, club sites). Most Friday pressers not yet published (Iraola 11am GMT pending; Arteta, Rose, Emery, Lampard, Frank, Moyes, Andrews, Glasner, Pochettino, O'Neil not found).

**Rebuild:** F1 rebuilt for all 20 teams (`gw15_sets1.py` 3-source tally, `gw15_sets2.py` evidence). Role changes carried into F2–F8.

**Stale 1.0 F2–F8 rows fixed** (rescale never touches 1.0s): Fofana (CHE) → .3, Quinten Timber (CRY) → .15, Dasilva (COV) → .35, Armstrong (EVE) → .25, Castagne (FUL) → .45. Also Baleba F2–F7 → 0 (out to 1 Feb).

**Key calls:**
- Suspended GW15 (F1 0, back GW16): Barcola, Mac Allister, Bassey, Dedić (F2 .8 with Livramento out), Andrés Baixauli.
- Van Dijk .6 (cap .75): swollen knee after Chelsea, Iraola "we hope… we'll see" (Wed); Sports Mole drops him (Gomez RB), FFS/FFP/RW/False 9 start him. Gomez .4. Gakpo .55 (Sports Mole + False 9 start him), Ngumoha .7, Munoz .7, Nyoni .9.
- Fulham: King out ~6 wks (Arbeloa via Hayters) → F7 .15, F8 .4; Sessegnon ~8 wks → 0 all; Larsson back GW17/18. Sports Mole XI = RotoWire: Cuenca .85, Tete .75, Kevin .65, Palacios .55, Gonzalo .3.
- Hull: Stroud out "at least another month" (Jakirovic) → ramp from F6. McBurnie back from ban.
- Newcastle: Livramento out (no date → ramp from F4); Miley RB .9.
- Brighton: Hurzeler "no new injury concerns", Dunk "not ready for Everton". Rutter .6 / Kostoulas .4, Boscagli .5, Costinha .6, Hinshelwood .75.
- Man City: Semenyo .65 (Sports Mole + False 9), Nunes RB .8, Khusanov .6 / Dias .55.
- Man Utd: Martinez .1 (expected to miss), Yoro out mid-Jan (F2–F3 0), Mainoo .55 (cap .75), Mount .55, Zirkzee .35.
- Spurs: De Zerbi "all available" (VdV, Williams-Barnett, Maddison, Tonali); Yahoo XI has Marmoush over Solanke → Solanke .75, Marmoush .35.
- Ipswich: back three with Greaves (False 9, SportsGambler) vs back four with Clarke (Sports Mole) → Greaves .45, Clarke .35.
- Palace: Mitchell .3 ("set to miss out again", Independent), Chilwell .5 (RotoWire XI).
- Arsenal: Saliba .65 / Konsa .35 (all 3 sources Saliba); Zubimendi 0 (FPL cap).
- Sunderland: Sadiki .75 cap (diagnosis Fri am pending; Rigg starts if out); Xhaka no date → ramp from F4.

**Checks:** F1 = 11.00 everywhere; F2–F8 within [11, 11.05]; 0 cap breaches. Backups at scratchpad `sl_before_gw15_initial.csv` / `sl_before_gw15_initial2.csv`.

**Re-check before deadline (Sat 12 Dec 13:30 UTC):** Iraola presser (Van Dijk), Sadiki diagnosis, Furlong, Okafor, Mitchell/Chilwell, Delap, Sports Mole Sunday XIs, Marmoush/Solanke.

## GW15 second sweep — Fri 11 Dec night (≈22:30 UTC)

**Inputs:** FPL flags 11 Dec 22:15 UTC; FFS Fri 11 Dec XIs + news text; RotoWire (11 Dec); FFP 11 Dec; Friday press conferences + Sports Mole / The False 9 / Last Word on Sports / Evening Standard XIs (agents). Sets `gw15_sets3.py` (sources), `gw15_sets4.py` (pressers).

**FPL flag moves:** van Dijk 75→50%; Okafor → out to 1 Jan; Aaronson out (foot fracture, ~3 months); Martinez 25%; Zubimendi out→75%; Igor Jesus 75% (fever); Stach, Nmecha 75%; Furlong out; Brobbey, Diarra 75%.

**Key calls:**
- **Van Dijk .35 (cap .5), F2 .85.** Iraola Fri: "He didn't train yesterday… day by day… some discomfort on the knee". Out of FFS, Sports Mole and LWoS XIs; in RotoWire, FFP, SI. Gomez .55 (Iraola: "ready to go").
- Liverpool wide: Munoz .8, Ngumoha .7, Gakpo .45 (one cameo back from calf).
- Leeds: Okafor [0,0,0,.2,.5,.7,.8,.85]; Aaronson 0 all; Longstaff .8, Nmecha .4 (RotoWire + LWoS), Stach .4, Wilson .35 (FFS); Ampadu .95.
- Arsenal: Arteta "Zubimendi going to be available" → .1 (bench per Sports Mole). White .7 / Timber .3 (FFS + SM + RotoWire). Sports Mole has Lewis-Skelly, Tzolis, Gyökeres → Havertz .7, Gyökeres .3, Eze .6, Tzolis .4, Bruno .6, Lewis-Skelly .35.
- Brighton: Kostoulas .7 / Rutter .4 (FFS + SM); Andrés's spot Wieffer .35 (FFS) / Boscagli .4 (SM) / Hinshelwood .3; Costinha .85.
- Palace: all XIs Osorio + Chilwell, no McNeil → Osorio .75, Chilwell .8, McNeil .25, Mitchell .15.
- Man Utd: Pochettino "Lisandro is out"; "Ayden and Matta were so good against Leipzig" → Heaven .45, Maguire .6; Mainoo .35, Santos .55, Mount .7.
- Forest: Glasner on Igor Jesus: "had a fever… couldn't train… assess how many minutes" → .25. Sports Mole/FFP: Diomande .85, Ndoye .6, Yates .7, Milenkovic .2. Delap .9.
- Sunderland: Sadiki .3 (forced off v Milan, recurring); Sports Mole has Diarra + Brobbey, no Isidor → Isidor .65, Brobbey .3, Diarra .3, Angulo .6.
- Newcastle: Osula .6 / Fernández-Pardo .35; Botman .35 / Burn .8; Joelinton .4.
- Chelsea: Emegha .45 / Welbeck .35 / Henderson .25.
- Man City: Semenyo .6 / Ndiaye .45; Dias .6 / Khusanov .5.
- Villa: Pau .85, Mings .15; Cash .6 / Harwood-Bellis .4; Gomes .6 / Goretzka .45.

**Checks:** F1 = 11.00 everywhere; F2–F8 in [11, 11.05]; 0 cap breaches. Backups `sl_before_gw15_fri_eve.csv`, `sl_before_gw15_fri_eve2.csv`.

**Still open for the deadline sweep (Sat 13:30 UTC):** van Dijk (any Sat training news), Sadiki diagnosis, Igor Jesus, Mainoo, Maguire; freeze the ledger.

## GW15 FINAL sweep — Sat 12 Dec 2026 (≈09:15–10:15 UTC, deadline 13:30 UTC)
Sources: FFS (all teams "Fri 11th Dec"), RotoWire ("Predicted Lineup"), FFP (10–11 Dec) — none changed since the Friday-night sweep. FPL flags unchanged since 11 Dec 22:15 UTC. Two evidence agents (Sat-morning reports). No weather risk found. Backup `sl_before_gw15_sat.csv`; F1 = 11 everywhere, F2–F8 in [11, 11.05], 0 cap breaches.
- **Newcastle:** Fernandez-Pardo F1 .35→.55, F2–F8 →.45; Osula F1 .60→.45, F2–F8 1.0→.60. FFS + RotoWire + Football Faithful (Sat 05:00) + Chronicle ("weighing" FP; Osula 8 games without a goal) vs FFP / False9 / Sports Mole (Osula). Form-based role change, so it carries into F2+.
- **Crystal Palace:** Chilwell .75→.65 (illness, FPL 75%, still undecided Sat per South London News); Mitchell .15→.20 (FFP starts him); Osorio .76→.65 and McNeil .25→.30 (False9 Sat: Strand Larsen for Osorio; ESPN keeps Osorio); Strand Larsen .15→.20.
- **Sunderland:** Sadiki .30→.25. No diagnosis published (due Fri morning); Sports Mole (Fri 20:47) leaves him out, Hard Tackle "doubtful".
- **Checked, no change:** van Dijk (no news since Iraola's Fri "day to day"; stays .35); Palmer/Rogers hotel incident (Chelsea not disciplining them; every XI incl. Standard Sat 08:25 starts both); Igor Jesus (fever, no Sat update; .25); Maguire vs Heaven (split; .63/.47); Mainoo .35; Rashford (assessment Sat) .05; Thiago, Ajer, Gómez, De Cuyper, Tavernier, Jackson, Gabriel no doubts raised.
- Ledger frozen: externals (FFS/RotoWire/FFP, 220 each) + Curated `--seed-ours --gw 15`. GW14 scored: FFS 85.9, Curated 85.0, FFP 84.5, RotoWire 79.5.
- **Last check, Sat 12 Dec ≈11:40 UTC:** FPL flags unchanged; FFS (all "Fri 11th Dec"), RotoWire (all "Predicted"), FFP (10–11 Dec) unchanged; searches for van Dijk / Sadiki / Rashford found nothing after Friday. No edits; frozen Curated XI stands.

## GW16 VERY EARLY sweep — Mon 14 Dec 2026 (GW15 still running: Hull v Spurs tonight; deadline Sat 19 Dec 11:00 UTC)

**Sources:** FPL flags 14 Dec; GW15 team sheets and minutes (FPL live data — context, not a veto); SportsGambler injuries (14 Dec 11:18); RotoWire injury lists; post-match manager quotes from three evidence agents. **No GW16 predicted XIs anywhere yet** (RotoWire "Unknown Lineup"; FFS still GW15, 11 Dec; FFP still GW15). Moderate moves only; re-check when XIs appear.
**Correction:** Palace's manager is **Thomas Frank** (Sage sacked around the November international break); league_state doc updated.

- **Bans:** Murillo 5th yellow at Sunderland → F1 0 (back GW17); Milenkovic 1.0, Jair .95, Diomande .70. Garnacho ineligible v parent club Chelsea → F1 0.
- **Our squad:** **Ajer** F1 1.0 → .60 (illness, missed GW15; Andrews "didn't quite pick up as we would have imagined"; FPL 75%; Sangaré, who covered at CB, .80). **Van Dijk** F1 .85 → .35, F2 .75, F3 .90 (50% flag; not in GW15 squad; Iraola "we don't know when we will have Virgil… a couple of days off"); Joe Gomez (started GW15) .60 / .25 / .10. Everyone else in the squad started GW15 with no doubts raised.
- **Villa** (Emery 13 Dec): Lindelöf .50 (75%, "small injury… we will check him tomorrow"), F2 .85; Goretzka .05 / .15 / .30 (off 6', hamstring or thigh); Mings "tired more than injured" .35; Pau Torres .95. The Coventry XI was rotation (Alysson came off the bench to score twice), so the regulars keep their numbers.
- **Sunderland:** Talbi .10 → ramp .30/.50/.65 and Isidor .10 → .25/.40 (hamstrings, no diagnosis; RotoWire OUT; FPL 75%); Sadiki .45 (Le Bris "should be back quickly… Wednesday or Sunday"); Le Fée 0 (FPL out) → F2 .40; Ballard 0. GW15-shape XI set explicitly: Danso .80, O'Nien .70, Meunier .70 (back from ban), Rigg .85, Ahoka .75, Angulo .80, Brobbey .90, Diarra .35, Fofana .35.
- **Chelsea:** Emegha .05 / .15 / .30 (hamstring, awaiting tests); Caicedo .70 (75%, "shouldn't be too bad"); Hato 0, João Pedro 0 (FPL out); Welbeck .55, Henderson .50.
- **Brentford:** Collins 0, Schuster 0 (SportsGambler 26 Dec); Yarmoliuk .20 (concussion sub; RotoWire "highly likely" to miss; FFS paraphrase of Andrews "be fine"); Damsgaard .70.
- **Palace:** Sarr 0 (not in squad, groin); Mitchell .35, F2 .85 (knee, not in squad); Chilwell .70 (started GW15); Osorio .60 then .50, McNeil .30 then .35, Mateta .85 then .80.
- **Man Utd:** Martinez .20 (25%); Cunha .70 (75%; Pochettino "small issues… day by day"); Heaven .35 (started GW15).
- **Arsenal:** Saka 0 / .15 / .50 (Arteta 11 Dec: "a week or 10 days before he starts with the team to train"; SportsGambler 30 Dec). Saliba started over Konsa and White over Timber → Saliba .70 then .62, Konsa .35 then .42, White .55 then .50, Timber .45 then .50; Tzolis .65.
- **Coventry:** Haji Wright 0 / .15; Awoniyi 0 through F4 (SportsGambler 16 Jan), ramp .20 / .35 / .45; Thomas-Asante .90 then .75. Lampard back to a back three: Hamer .60 then .50 (started over Grimes), Dasilva .60 then .45, Grimes .40 then .45, Gboho .65 then .70.
- **GW15 selection carry-overs:** Everton Dibling .45 / O'Brien .30 (dropped); Ipswich Greaves .45 / Clarke .30 (back three); Leeds Stach .35 (hip flared in the warm-up) / Wilson .55; Liverpool Gravenberch 0 (Sports Mole: possible return 26 Dec), Ipswich Furlong 0.
- **Checked, no change:** Jacquet (knock early v Leeds but played 90); Semenyo (HT off with illness); Newcastle illness pair Willock / Elanga (75%, already ≤ .50); De Ligt .60; Kovačić 0; Dunk (SportsGambler 20 Dec, FPL out) stays 0.

**Checks:** F1 = 11.00 everywhere; F2–F8 in [11, 11.05]; 0 cap breaches. Backup scratchpad `sl_before_gw16_early.csv`; sets `gw16_sets1.py`.
**Re-check when XIs land (FFS/RotoWire ~Thu–Fri):** Ajer, van Dijk, Lindelöf, Goretzka, Talbi/Isidor scans, Emegha tests, Caicedo, Cunha/De Ligt, Yarmoliuk protocol, Mitchell, plus Hull v Spurs (Mon) and the cup ties Wed 16 Dec (Liverpool v Bournemouth, Palace v Sunderland).

## GW16 EARLY sweep 2 — Tue 15 Dec 2026 (deadline Sat 19 Dec 11:00 UTC)

**Sources:** RotoWire GW16 predicted XIs (first to publish); FPL flags 15 Dec; GW13–15 team sheets incl. Hull v Spurs (Mon). FFS still on GW15 (11 Dec). One source only, so moderate moves, mostly where RotoWire and the last two team sheets agree.

- **Our squad:** no changes. RotoWire starts all 13 regulars, plus van Dijk and Ajer (both marked QUES). Van Dijk stays at .35 until the Liverpool v Bournemouth cup tie on Wednesday; Ajer stays at .60.
- **Flags:** McBurnie 75% (thigh; started, off 55') → F1 capped at .75. Van Hecke 75% (illness) and Tonali 75% (unspecified) both missed Monday. Tosin 75% (calf, off at HT). Endo out until 30 Jan.
- **Spurs rebuilt** from GW14–15 team sheets plus RotoWire:
  - Mateus Fernandes .92 → .25: not in the squad for GW14 or GW15, no flag. F2+ .30.
  - Robertson .36 → .75, Bentancur .19 → .75, Maddison .37 → .60, Williams-Barnett .27 → .55: all started both games. F2+ .60 / .55 / .57 / .40.
  - Van Hecke .70, Tonali .65 (F2 1.0 / .97). VdV .90, Solanke .80, Udogie .30, Marmoush .50, Gray / Bergvall .30.
- **Villa — Harwood-Bellis row had been stuck at 0 since ~GW12:** earlier single-value edits only set F1, and each rollover pulled F2's 0 forward. He started GW14 and GW15; FFS (11 Dec) says he's "getting the nod"; RotoWire starts him at CB with Lindelöf out. Now .60, F2+ .35. Mbaye .03 → .35 (started GW15, RotoWire XI). Alysson .99 → .75. Lindelöf .40, Cash .60, Torres .90, Gomes .75.
- **Hull:** Belloumi 1.0 → .55 (benched GW14 and GW15; RotoWire out). Giles .60, Gourna-Douath .70, Egan .75.
- **Newcastle:** Dedić .65 (back from ban, but RotoWire has Miley at RB; Miley .60). Joelinton .70, Murphy .50, Fernandez-Pardo .55 (all started GW15); Osula .45.
- **Smaller moves:**
  - Man City: Dias .85 (RotoWire picks Nunes, .60).
  - Brighton: Hinshelwood .06 → .25 (started 2 of the last 3), Kadioglu .55, Svoboda .40, Costinha .50, Rutter .45.
  - Brentford: Jensen .30, Schade .45, Anthony .70, Damsgaard .75, Sangaré .85.
  - Sunderland: Meunier .50 (RotoWire has Mukiele + Hume).
  - Ipswich: Maeda .40, Flemming .40.
  - Man Utd: Andrey Santos .30 (started GW14–15; Pochettino's first XI unknown).
- **Checked, no change:** Liverpool's Victor Muñoz and Nyoni covered the Barcola and Mac Allister bans; both are back. Coventry: RotoWire's back four differs from Lampard's GW15 back three; kept to the team sheet.

**Checks:** F1 = 11.00 everywhere; F2–F8 in [11, 11.05]; 0 cap breaches. Backup scratchpad `sl_before_gw16_early2.csv`; sets `gw16_sets2.py`.
**Next:** cup ties Wed (Liverpool v Bournemouth: van Dijk, and Hill/Tavernier rotation; Palace v Sunderland); FFS GW16 XIs (~Wed–Thu); pressers Thu–Fri.


## GW16 lineup check (new tool) — Wed 16 Dec 2026

First run of `tools/lineups.py check` (replaces the scratchpad apply scripts; see README). No edits made.
- **Hard checks:** all pass (F1 = 11 everywhere, F2–F8 in [11, 11.05], no value above its FPL flag).
- **Stuck:** Brighton – Svoboda F1 .40 but F2–F8 .03 (an F1-only edit from sweep 2). Decide whether .40 is this week only or should carry forward.
- **Started 2+ of GW13–15 but ~0 now:** Sessegnon, Okafor, Yoro (all FPL-flagged injured, correct); Muñoz, Nyoni (ban cover, already checked in sweep 2).

## GW16 EARLY sweep 3 — Wed 16 Dec 2026 (evening)

**Sources:** RotoWire GW16 (re-fetched Wed; changes since Tue: Hull McBurnie → Ansah, Sunderland Danso → Meunier), Fantasy Football Pundit GW16 (updated 16 Dec), FFS news 13–16 Dec (FFS GW16 XIs not out yet), FPL flags 16 Dec (Mingueza flag cleared; Browne ankle, out), cup ties: Liverpool 4-2 Bournemouth (Wed; heavily rotated, van Dijk and Gravenberch absent, Isak/Wirtz/Szoboszlai/Gakpo benched, Barcola 67', Tavernier off at HT with no knock reported, Hill 90), Palace 1-0 Sunderland (Wed; Frank 9 changes, Mingueza unused sub; Rigg off at HT, "appeared to experience discomfort in his leg" — one unopened Sunderland Echo snippet), Man City 5-0 Bradford (Tue; Dias/Semenyo/Nunes 90, Haaland/Anderson/Gvardiol/Fernandez/Donnarumma rested, Khusanov/Guéhi/Doku unused). First sweep run through `tools/lineups.py apply` (sets: scratchpad `gw16_sets3.py`; backup `outputs/lineup_backups/starting_lineups_20261216_234909.csv`).

- **Our squad:** van Dijk held at .35 (missed the cup too; Iraola "let's see after Bournemouth"; RotoWire QUES start, FFP 60% doubt). Barcola 1.0 → .90 (FFP omits him from its whole Liverpool list — one source; RotoWire starts him; played 67' Wed). Tavernier, Hill stay 1.0 (both sources start them). De Cuyper, Gomez, Verbruggen unchanged.
- **Liverpool:** Szoboszlai .70 → .85 (rested Wed, both start), Ngumoha .21 → .30 (FFP 70% start), Joe Gomez .60 → .55.
- **Man City:** Khusanov .56 → .70, Gvardiol/Guéhi .71 → .85 (both sources start, rested Tue), Dias .85 → .70 (played 90 Tue; RotoWire benches, FFP 60%), Bouaddi .36 → .50, Nunes .60 → .55, O'Reilly .51 → .40.
- **Hull:** McBurnie .75 → .55, F2 1.0 → .85 (quad, "see after an examination"; RotoWire now QUES and out of its XI, FFP 80% doubt, FPL 75%). Ansah 0 → .25 / .15 (RotoWire starts him).
- **Brighton:** Svoboda .40 → .30 with GW17 .20, GW18 .10, then .05 (Dunk ramping back; the stuck F1-only row from sweep 2). Kadioglu .55 → .70, Kostoulas .45 → .55, Costinha .50 → .35, Hinshelwood .25 → .35, Wieffer .08 → .15 (FFP only).
- **Sunderland:** Danso .83 → .70, Meunier .50 → .60 (sources split), Sadiki .45 → .55, Rigg .88 → .80 (possible knock, one report).
- **Others (both sources agree):** Timber .45 → .65 / White .55 → .35; Villa Alysson .75 → .65, Mbaye .35 → .40, Mings .20 → .30 (FFP 60%); Chelsea Welbeck .55 → .60, Henderson .50 → .40; Coventry Yirenkyi .23 → .30, Hamer .60 → .50; Fulham Tete .50 → .55, Kevin .55 → .60; Ipswich Greaves .45 → .50; Leeds Wilson .55 → .65; Man Utd Rashford .20 → .30; Newcastle Ramsey .45 → .55, Murphy .50 → .55, Fernandez-Pardo .55 → .65, Dedić .65 → .55; Everton Dibling .45 → .55.

**Checks:** `tools/lineups.py check` — 0 failures (F1 = 11, F2–F8 in [11, 11.05], no flag breaches). Warnings: Sessegnon, Okafor, Yoro (injured, correct); Muñoz, Nyoni (Liverpool ban cover; both started the cup Wed — rotation players, leave).
**Next:** Fleetwood v Everton (Thu 17 Dec cup); FFS GW16 XIs (~Thu); pressers Thu–Fri (van Dijk, McBurnie, Rigg, Caicedo, Cunha/De Ligt, Mitchell); final sweep + ledger freeze before Sat 11:00 UTC.

## GW16 sweep 4 — Thu 17 Dec 2026 (midday)

**Sources:** RotoWire (17 Dec; only change since Wed: Man City Semenyo → Ndiaye); FFS GW16 XIs for 10 teams (17 Dec; the other 10 still GW15); FFP (16–17 Dec, now at /fantasy-premier-league-team-news/); FPL flags 17 Dec (Rigg new 75% "unspecified"; Isidor 75 → 50%; Talbi "expected back 16 Jan"); post-cup/early-week quotes. No Thursday presser content indexed yet (Le Bris, Jakirović, Alonso, Lampard, Farke, Jaïssle scheduled). Sets: scratchpad `gw16_sets4.py`.

- **Our squad:** no changes. Van Dijk held .35 (no new news; RotoWire QUES start, FFP 60% doubt, Sports Mole "major doubt"). Ajer .60 ("late fitness test", RotoWire QUES start, FFP 80% doubt, FFS starts). Barcola .90 (FFP now 70%, all three start). Tavernier 1.0 (all three start; HT sub in cup unexplained). Caicedo .70 held (Athletic: "unlikely to regain full fitness for several weeks"; all three still start him).
- **Hull:** McBurnie .55 → .35, F2 .85 → .60, F3 .80 (RotoWire now OUT; Telegraph via Sports Mole "three to four weeks"; FFP 80% from 16 Dec; FPL 75%). Ansah .25 → .40, F2 .30.
- **Sunderland:** Talbi 0 through GW19, then .15/.35/.55/.65 (Le Bris "between two and four weeks"; FPL back 16 Jan). Rigg .80 → .65 (flag 75%; Le Bris: subbed as "planned for 55 minutes, but he felt just discomfort… we'll see on Sunday"; RotoWire QUES start, FFP 70%). Others rescaled.
- **Villa** (sources split on the back four; Emery "everybody is okay"): Torres .90 → .80, Mings .30 → .40 (FFS + FFP start), Cash .60 → .65, Mbaye .40 → .55 (RotoWire + FFS start), Alysson .65 → .50.
- **Chelsea:** Welbeck .60 → .45 (only FFP starts), Estêvão .52 → .55, Lacroix 0 → .25 (RotoWire starts), Fofana .35 → .20.
- **Spurs:** van Hecke .70 → .80, Tonali .65 → .75 (De Zerbi: "Tonali and JP can play on Saturday"), Adarabioyo .20 → .10 (calf, "maybe a muscular injury").
- **Newcastle:** Ramsey, Murphy .55 → .65 (RotoWire + FFP 70%); Osula, Elanga .42 → .35.
- **Others:** Brighton Hinshelwood .35 → .50, Wieffer .15 → .25; Coventry Thomas-Asante .90 → .80, Mason-Clark .10 → .20 (FFS's Coventry XI differs by five players); City Bouaddi .50 → .60; Palace Khalaili .30 → .20; Everton George .38 → .30; Forest Aina .17 → .25, Igor Jesus .40 → .30; Ipswich Greaves .50 → .55; Man Utd Amad .37 → .30; Leeds Rodon .34 → .25; Bournemouth Kluivert .55 → .70; Fulham Tete .55 → .60.
- **Held, sources split:** Arsenal Timber .65 / White .35 (FFS now has White); Fulham Kevin/Palacios (FFS has Zepa + Manuel Ángel); Sunderland Danso/Meunier.

**Checks:** 0 failures; new LOW warning for Talbi (injured, correct).
**Next:** Brighton v Panathinaikos (Thu night, rotation read for Sunday); Fleetwood v Everton (Thu night); Thursday/Friday pressers (Iraola on van Dijk, Andrews on Ajer, Jakirović on McBurnie scan, Arteta); FFS's other 10 XIs; final sweep + ledger freeze before Sat 11:00 UTC.
