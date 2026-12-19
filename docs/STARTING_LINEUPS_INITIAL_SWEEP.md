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

## GW16 sweep 5 — Thu 17 Dec 2026 (evening)

**Sources:** Thursday pressers (Jakirović, Le Bris, Alonso, Farke, Arbeloa, Jaïssle, Rose, Lampard — via FFS live blog, Hayters, BBC/Yahoo); FPL flags 17 Dec pm (McBurnie 0 "unknown return"; Caicedo cleared; João Pedro, Larsson, Smith Rowe 75%; Calvert-Lewin, Gudmundsson, Justin "Knock – 75%"; Isidor 75%); FFS now GW16 for all 20 teams; FFP updated CHE/FUL/HUL/LEE/NEW/SUN on 17 Dec; RotoWire unchanged; Thursday team sheets: Brighton at Panathinaikos (XI Verbruggen; Costinha, Vušković, Boscagli, Hadjam; Chema, Gross, Ayari; Rutter, Osman, Kostoulas — Gómez, De Cuyper, Kadıoğlu, Hinshelwood on the bench), Fleetwood v Everton (XI Pickford; Röhl, Keane, Tarkowski, Mykolenko; Garner, Dewsbury-Hall; Dibling, Armstrong, George; Barry — Branthwaite, Grealish, Hackney on the bench). Sets: scratchpad `gw16_sets5.py`.

- **Our squad:** no changes. Gómez and De Cuyper were benched in Europe tonight (fresher for Sunday). Van Dijk held .35: FFS now leaves him out (75% doubt, Szoboszlai at RB, Nyoni in midfield); RotoWire QUES start; FFP 60% doubt. Liverpool's presser is Friday.
- **Hull:** McBurnie 0 through GW18, then .10/.35/.70/.90/1.0 (Jakirović: "at least it's three to four weeks… five weeks is too long"). Ansah .40 → .70, F2–F3 .60 ("We have Ansah there, we have Vaz"; RotoWire + FFS start, FFP 60%). Giles 0, F2 .35, F3 .50 (calf; "hopes he could return for the Boxing Day game"; no FPL flag yet). Norton-Cuffy .57 → .70, Gelhardt .03 → .10. Belloumi "will be in the squad" (rescaled to .60).
- **Leeds:** Calvert-Lewin .75, Gudmundsson .75, Justin .70 (FPL 75% caps; Farke "late calls but I'm carefully optimistic I will have them all available"). Cover: Rodon .50 (RotoWire starts him for Justin), Wilson .80, Longstaff .85, Stach .35, Nmecha/Bard .15.
- **Chelsea:** Caicedo .70 → .90 ("Yes, Moises is fine for the game"; flag cleared). João Pedro 0 → .25, F2 .40 ("in contention… trained really well"; FFP 60% start, FFS 75% doubt bench, RotoWire QUES bench). Lacroix .25 → .35 ("returned to fitness"; RotoWire starts). Welbeck/Henderson rescaled to ~.25.
- **Fulham:** Larsson .05 / F2 .30; Smith Rowe .05, then .30/.35/.40 (Arbeloa: "training with us again… If they aren't ready for Saturday, then it will maybe be the next game").
- **Sunderland:** Sadiki .55 → .40 (Le Bris: "the kick on his calf is located in the wrong place"), Isidor .10 → .15 ("minor… stay cautious"), Ballard 0 → .20 ("will train with the team today"). Rigg held .65 (not mentioned Thursday).
- **Brighton** (post-Europe rotation): Kadıoğlu .70 → .80, Hinshelwood .50 → .55 (both benched Thu); Chema .76 → .65, Ayari .65 → .55, Rutter .30 → .25 (started Thu); Wieffer .25 → .15 (not in Thursday's squad).
- **Everton** (post-cup): Grealish .87 → .90, Hackney .77 → .80 (benched Thu); Dibling .56 → .50 (started Thu).
- **Liverpool:** Nyoni 0 → .20 (FFS starts, FFP 50%).

**Checks:** 0 failures; new LOW warning for McBurnie (injured, correct).
**Next:** Friday pressers (Iraola on van Dijk, Andrews on Ajer, Hürzeler, Moyes, Maresca, Arteta, Pochettino); final sweep + source-ledger freeze before Sat 11:00 UTC.

## GW16 final sweep — Fri 18 Dec 2026 (evening)

**Sources:** Friday pressers (Iraola, De Zerbi, Maresca, Andrews, Hürzeler via Argus/FFS (Thu night), O'Neil, Glasner, Moyes, Frank, Arteta, Pochettino, Emery), opened by four evidence agents (official club sites, Hayters, FFS live blogs, Sports Mole, Evening Standard, SB Nation/Yahoo, TWTD, ToffeeWeb, thefalse9 and others; quotes dated 17–18 Dec). Predicted XIs re-pulled Fri: RotoWire (changes: Hull Norton-Cuffy for Giles; Everton O'Brien in at RB, Dibling out); FFS (Fri updates for CHE/FUL/HUL/LEE/NEW/SUN — Sunderland now Diarra in, Rigg and Sadiki out); FFP (Fri updates for BRE/EVE/IPS/LIV/MCI/MUN — Joe Gomez 70% start, van Dijk 40% bench, Armstrong 70% / Hackney 40%, Zirkzee 50%). FPL flags 18 Dec: van Dijk 25%, Mitchell 25%, Hackney 75%, Lisandro Martínez 50%, Le Fée 50%; Williams-Barnett "fatigue – back 26 Dec", Wood, Q. Timber, Ahanor, Kovačić out; Tonali, van Hecke, Yarmoliuk, Igor Jesus cleared. Thursday cup ties: Panathinaikos 1-1 Brighton (Kadıoğlu unused; Hinshelwood, De Cuyper, Gómez sub; Struijk, Wieffer, Minteh not in squad), Fleetwood 0-4 Everton (Keane and Armstrong started; Hackney, Grealish sub). Sets: scratchpad `gw16_sets6.py`; backup `outputs/lineup_backups/starting_lineups_20261218_172510.csv`.

- **Our squad:** van Dijk .28 → .20 (flag 25%; Iraola: "going to be difficult but I don't want to say no… Virgil is improving"; FFS out, FFP 40% bench, RotoWire QUES start). F2 .75 held (GW17). Ajer .60 → .70 (Andrews: "he has trained, we have built him up, so he is in a reasonably good place"; flag 75%; all three start). Barcola .90 → .85 (FFP 70%; SI/SB Nation start him, Sports Mole and Brit Brief prefer Muñoz). Everyone else unchanged at 1.0; Chelsea play Monday with nothing new after Thursday.
- **Aston Villa:** Lindelöf 0, then .10/.35/.65/.90/1.0 (Emery: "Goretzka is three or four weeks and Lindelöf two weeks"); Goretzka 0 through GW19, then .05/.20/.28. Harwood-Bellis .60 → .90 (F2 .85, fading to .40 by GW21), Gomes .75 → .95 (fading to .65 as Goretzka returns). Cash .65 → .80 (all four XIs that predate the presser start him), Mbaye .55 → .70. Torres .80 → .55 and Mings .40 → .45 (sources split 2–2); Alysson .50 → .40; Wan-Bissaka .26 → .12.
- **Liverpool:** Nyoni .20 → .40, then .25/.20/.15 (Gravenberch out with heel pain; FFS, SI, SB Nation and Sports Mole start him; FFP 50%). Mac Allister 1.0 → .85 (90 minutes Wednesday; FFP 70%). Araújo .88 → .92 (Araújo–Jacquet "a given" if van Dijk misses). Muñoz .06 → .15 (two goals Wednesday; in two outlets' XIs). Gomez .55 and Szoboszlai .85 held (RB split: FFS/SB Nation Szoboszlai; FFP/SI/Sports Mole Gomez). Frimpong .22 → .15.
- **Spurs:** Williams-Barnett 0 (De Zerbi: "no Luca Williams-Barnett… fatigue… the next game he is available"). Tosin 0 ("out injured"). Tel .15 → .70, then .45 (back from ankle; in every Friday XI). Van Hecke .75 → .85, Tonali .75 → .86 ("Van Hecke and Tonali are available"). Robertson .75 → .55 / Udogie .29 → .45 (split 4–3). Maddison .60 held (fitness managed post-ACL; in 4 of 6 XIs). Marmoush .49 → .35, Bentancur .75 → .83.
- **Brighton:** Struijk .65 → .55 (Hürzeler: "small issue… We hope that he is available"); Svoboda .26 → .35, Costinha .31 → .30. Wieffer .15 → .22 (missed Athens only because he isn't in the Conference League squad). Kadıoğlu .80 → .82 (unused Thu). Chema .65 → .62, Ayari .55 → .48 (both 90 minutes Thu). Hinshelwood .58, Kostoulas .58. No Friday presser published by 17:15.
- **Everton:** Hackney .80 → .55 (Moyes: "a little bit of concern about Hayden… a knock – that's why we didn't start him"; flag 75%; FFP 40%). Armstrong .21 → .42 (FFP 70% start). Röhl .88, Dibling .52, O'Brien .30 (RotoWire RB).
- **Crystal Palace:** Mitchell .35 → .15, F2 .70 (Frank: "It could be too tight with this game"; flag 25%). Q. Timber 0, then .05/.10 (sprained ligament, "two to three weeks"). Ahanor 0 ("out for weeks"). Sarr F2 .30 → .10, F3 .25 ("back running… not yet training with the team"). Chilwell .71 → .80, Mingueza .66 → .75, Canvot .72 → .80 (unchanged GW15 XI in every source). Benítez .11 → .05.
- **Newcastle:** Miley .60 → .70, Dedić .55 → .40 (Jaïssle on keeping Miley at RB: "due to his performance at least I consider that"; most XIs). Thiaw .65 → .88 (in every XI; looked under-set). Fernández-Pardo .65 → .80, Ramsey/Murphy .65 → .72, Joelinton .70 → .75. Elanga .35 → .25, Willock .36 → .22 (back from illness, squad only); Osula .35 → .25.
- **Forest:** Wood 0 through GW17, then .03/.06 (Glasner: "two to three weeks"). Diomande .70 → .90 (Murillo banned). Igor Jesus .30 → .33 ("Igor is back"). Aina .25 → .17 (back three, no full-back slot).
- **Sunderland:** Rigg .65 → .52 (FFS now leaves him out; RotoWire QUES start; FFP 70%). Diarra .39 → .50 (FFS starts him). Brobbey ~1.0 → .85 (FFP 60%; Isidor .17). Sadiki .40 held, F2 1.0 → .85 (calf "located in the wrong place"). Ahoka .83 → .90, O'Nien .78 → .85 (all three start). Alderete .15 → .05 ("dizziness", not seen for three weeks). Le Fée 0 → .06 (flag 50%, "just on the edge to go back to training").
- **Ipswich** (O'Neil: "a little bit of an illness going around… a couple of the lads missed training today. I won't confirm names"; last XI back five): Greaves .55 → .75, Fatawu .61 → .75 (both started GW15, all three sources start them). Diop 1.0 → .80 (off at HT GW15; FFS omits him). Kipré 0 → .25, Matusiwa 0 → .15 (both on at HT; FFS starts both). Flemming .37 → .45 / Emersonn .71 → .55 (RotoWire and FFS start Flemming). Maeda .37 → .17, Philogene .26 → .12 (unused GW15).
- **Arsenal:** White .35 → .55, Timber .65 → .45 (White started GW15; Arteta: "Ben had a great game"; FFS and SB Nation start White, RotoWire and FFP Timber). Saliba .70 → .80 / Konsa .35 → .22, Bruno Guimarães .65 → .80 / Lewis-Skelly .25 → .15 (unchanged GW15 XI in all three).
- **Man Utd** (Pochettino on Cunha, De Ligt, Martínez: "we need to evaluate the situation day by day"; Heaven "He's available"): Cunha .70 → .60, De Ligt .60 → .55, Heaven .31 held. Mount .42 → .50, Andrey Santos .29 → .38, Zirkzee .28 → .40 (all started GW15). Mainoo .79 → .70, Amad .30 → .23.
- **Fulham:** Palacios .37 → .55 (FFS Fri, FFP, four more XIs start him), Gonzalo García .55 → .40 (only RotoWire). Tete .60 → .70 / Castagne .37 → .30. Larsson and Smith Rowe held at .05 (FFS: "more likely ready for Boxing Day").
- **Hull:** Norton-Cuffy .70 → .85 (in for Giles in RotoWire and FFS). Ansah .70 → .75, Belloumi .60 → .40 (FFS: "may have to content himself with bench duty"). Gourna-Douath .77 → .80.
- **Smaller:** Bournemouth Scott .65 → .85 (rested midweek; Rose: "No, no injuries. Some players are fatigued"), Christie .30 → .15. Brentford Sangaré .85 → .80, Yarmoliuk .20 → .25 ("he's okay now"). Leeds Rodon .50 → .44, Bard .15 → .20 (Farke's three 75% knocks held at .75/.75/.70 — FFS: when he says "carefully optimistic" the players usually start).
- **Held:** Man City (Maresca: "apart from Mateo Kovacic, we are all fit"); Chelsea (no new news; play Monday); Coventry (back three v back four still split; no new news); Bournemouth's Kroupi v Kluivert (only thefalse9 starts Kroupi).

**Checks:** `tools/lineups.py check` — 0 failures (F1 = 11, F2–F8 in [11, 11.05], no flag breaches). Warnings: Sessegnon, McBurnie, Okafor, Yoro, Talbi (all injured, correct). The Liverpool Muñoz/Nyoni warnings have cleared.
**Ledger frozen Fri evening:** externals `inputs/source_history/gw16_external.csv` (FFS, RotoWire, FFP, 220 each, no unmatched names) + Curated `--seed-ours --gw 16`. If anything changes Saturday morning, edit and re-run `--seed-ours --gw 16`.
**Next:** Tyrone re-runs `--gw 16`. A quick Saturday-morning check before 11:00 UTC is optional: Liverpool (van Dijk), Ipswich illness names, Brighton presser if it lands late.

## GW16 consistency pass — Fri 18 Dec 2026 (~21:15 UTC)

**Why:** Ajer's FPL flag cleared, and Tyrone asked for the same treatment for every player. Compared every F1 with the three sites (re-pulled Fri night) and looked for outliers: anyone all three start, with no flag or manager doubt, sitting well below ~.85 (sources-agree players have started ~90% of the time), and anyone high with little source support.

**New since the final sweep:** FPL flags — Ajer cleared, Struijk 75%, Lindelöf out (back 2 Jan), Goretzka out (back 16 Jan). RotoWire changed four XIs: Liverpool Joe Gomez for van Dijk; Spurs Maddison for Bergvall; Forest Igor Jesus for Ndoye; Man Utd Mount for Cunha (Mbeumo up front). FFS and FFP XIs unchanged. **Brighton:** no Ipswich presser on the club's news page; FFS Friday blog has only Thursday's post-match quote (Struijk "we hope that he is available"; hoped Wieffer and Minteh would train Friday). FFS also notes Chema missed GW15 through suspension and is available, which may be why FFP (16 Dec) omits him.

- **Our squad:** Ajer .70 → .88. Van Dijk .20 → .12 (no site starts him now). Barcola .85, the rest 1.0.
- **Raised (all three start, no flag):** Khusanov .80, Guéhi/Gvardiol/Enzo Fernández .88, Bouaddi .72; Miley .88; Shaw .88; Mfuni .80; Anthony .78; Lavia .82; Palestra .75; Acheampong .85; Canvot .85; Bruno Guimarães .85; Fatawu .80; Fernández-Pardo .85; van Hecke/Tonali .88; Hinshelwood .65, Kostoulas .62, Kadıoğlu .85. Chema .70 (RotoWire + FFS). Struijk .60 (flagged).
- **Lowered (thin support):** Dias .70 → .55 (FFP only of the three), O'Reilly .20, Foden .15, Schade .40, Dasilva .45, Torp .75, Emersonn .48, Bergvall .22, Wieffer .15.
- **RotoWire changes:** Joe Gomez .68, Maddison .68, Igor Jesus .45 / Ndoye .52, Mount .65 / Cunha .45.
- **Still split:** Timber/White, Torres/Mings, Robertson/Udogie, Tel/Marmoush, Estêvão/Lacroix/Welbeck/João Pedro.

**Checks:** 0 failures; same five injured-player warnings. Sets: scratchpad `gw16_sets7.py`. Ledger re-frozen with RotoWire's Friday-night XIs and our updated XI.

## GW16 deadline-morning sweep — Sat 19 Dec 2026 (~07:30 UTC)

**Sources:** FFS re-dated 18 of 20 teams Saturday morning (all but Man Utd and Forest); RotoWire live; FFP (unchanged since Fri); premierleague.com matchweek 16 line-ups; four evidence agents across all 20 clubs (Sports Mole, SI, Standard, Yahoo/SB Nation, thefalse9, TNT, MEN, City Xtra, Hayters, EADT/Stuart Watson, TWTD, club sites and others). FPL flags unchanged overnight. No confirmed XIs, credible leaks, travelling squads or overnight injuries found for any club. Sets: scratchpad `gw16_sets8.py`; backup `outputs/lineup_backups/starting_lineups_20261219_093714.csv`.

**Method:** counted who starts in each outlet's XI (copies such as Football Faithful = Sports Mole discounted), then adjusted for press conferences and stated reasons.

- **Our squad:** Barcola .85 → .80 (starts for FFS, RotoWire, SI and FFP at 70%; left out by Sports Mole and Brit Brief; Muñoz scored twice midweek). Tavernier 1.0 → .95 (off at half-time midweek, on four bookings, Rose: "some players are fatigued"; FFS floats Adli for them but still starts them, as does every XI bar one fan piece). Van Dijk .12 held (Iraola: "I don't want to say no"; no training sighting). Ajer .88 held (in every opened XI). Rest 1.0. Jackson is eligible v Chelsea: a sale, not a loan (Garnacho is the ineligible one).
- **Brighton:** the pre-Ipswich presser was published Sat 06:00 UTC: nothing on Struijk/Wieffer/Minteh; "We have to manage the load". Struijk .50, Svoboda .38 (FFS now starts Svoboda), Hinshelwood .80 and Kadıoğlu .90 (every XI), Ayari .28, Chema .66, Wieffer .24 (wasn't in the European squad, so not an injury), Kostoulas .66. Later weeks: Hinshelwood .19 → .42, Kadıoğlu .39 → .60, Kostoulas .40 → .50, offset by Costinha, Ayari, Rutter (the old later weeks predated them becoming regular starters).
- **Ipswich:** Matusiwa .15 → .48 (EADT, FFS, Yahoo, thefalse9; O'Neil praised the second half v Newcastle), then .25; Lukic .85 → .58, then .72. Emersonn .52 / Flemming .47. Ill players still unnamed.
- **Chelsea:** João Pedro .25 → .30 (Alonso: "Three good days of training… I am optimistic"), Welbeck .36, Estevão .46: still a three-way split. **Villa:** Torres .62 / Mings .40, Mbaye .75 / Alysson .33.
- **Liverpool:** Mac Allister .82, Nyoni .45, Gakpo .90, Araújo .94, Muñoz .18, Gomez .66. **Spurs:** Maddison .58 / Bergvall .33 (FFS switched), Robertson .56 / Udogie .44, van Hecke and Tonali .92 (De Zerbi: "available").
- **Man City:** Guéhi, Gvardiol, Enzo .92-.93 and Doku .90 (in all 13 XIs), Bouaddi .80, Ndiaye .68 / Semenyo .45, Dias .57, Nunes .58, Khusanov .82. **Hull:** Egan .88, Ansah .70 (Sports Mole: fitness test).
- **Man Utd:** Tielemans .85 (later weeks .75), Mount .66, Cunha .52 (seen training; squad decided after Saturday's session), De Ligt .50 / Heaven .30 / Martínez .24, Santos .44, Zirkzee .20. **Arsenal:** Tzolis .72 / Eze .36; White .55 / Timber .45 held (7-5 for White).
- **Bournemouth:** Adams .85 / Cook .18, Rayan .88, Adli .16. **Coventry:** Yirenkyi .65 (later weeks .50 easing to .40), Torp .55 (.68+), Bobby Thomas .72, Amenda .15. **Brentford:** Sangaré .72 / Yarmoliuk .32 (FFS switched). **Newcastle:** Dedić .27, front three and midfield up. **Leeds:** held (RotoWire now Rodon for Justin, but most others keep Justin); Wilson .84. **Fulham:** Palacios .70 / Gonzalo .32 (later weeks moved part-way).
- **Everton:** Hackney .50 / Armstrong .48; O'Brien .36, Dibling .54. **Forest:** Ndoye .60 / Igor Jesus .38. **Sunderland:** Rigg .62, Danso .86, Meunier .55, Diarra .42, Sadiki .30, Ta Bi .10. **Palace:** held.

**Checks:** 0 failures, same five injured-player warnings. Ledger re-frozen (`gw16_external.csv`: 14 FFS swaps, 2 RotoWire swaps) plus `--seed-ours`.

### Source scores applied (Sat 19 Dec, ~07:50 UTC)

**Trust going into GW16 (GW1-15 scored):** FFS 87.6%, ours 87.4%, RotoWire 85.7% (last three weeks 81.5%), FFP 84.5%. When sites split, FFS's player starts 59% v RotoWire's 42%. Full tables: `docs/SOURCE_ACCURACY_CAPTURE.md`; refresh with `tools/source_history.py --trust`.

**Used to re-check this sweep's split calls** (moved part-way toward the historical rate, keeping the other outlets and press conferences in the mix; sets `gw16_sets9.py`):
- Bournemouth Adams .85 → .75 / Cook .28, Rayan .88 → .80 / Adli .24 (FFS alone, but FFS alone is right about half the time).
- Everton Armstrong .48 → .56 / Hackney .42 (FFS + FFP v RotoWire); O'Brien .36 → .46 / Dibling .46 (FFS + RotoWire v FFP and most previews).
- Brentford Yarmoliuk .32 → .38 / Sangaré .64. Ipswich Flemming .47 → .54 / Emersonn .45. Spurs Bergvall .33 → .38 / Maddison .54.
- Man City Ndiaye .73 / Semenyo .40, Nunes .62 / Dias .52. Sunderland Fofana .33, Sadiki .36, Meunier .57, Rigg .61. Coventry Mason-Clark .38 / Gboho .52.
- Our squad: no changes. Checks: 0 failures; `--seed-ours` re-frozen.

**Follow-up (Sat 19 Dec, ~08:00 UTC):** João Pedro F3 .31 → .40, level with F2 (the dip had no logged reason; GW18 is three days after GW17), taken from Welbeck (.40 → .36) and Estêvão (.45 → .41). Superseded the same morning by the returning-players review below. Sets `gw16_sets10.py`.

### Returning players review + five role fixes (Sat 19 Dec, ~08:10 UTC)

**Why:** Tyrone spotted that João Pedro's later weeks (.40-.48) sat near the bad-case number even though a return is expected: if they start Monday the numbers would nearly double. The later weeks must already be the weighted average of what could happen. The method is now in `inputs/curation_sources.md` ("Returning players").

**João Pedro worked example** (chances of each are judgement): starts GW16 30%, comes on 45%, misses 25%.

| If GW16 is… | GW17 | GW18 | GW19 | GW20 | GW21+ |
|---|---|---|---|---|---|
| starts | .80 | .65 | .80 | .75 | .85 |
| comes on | .60 | .55 | .67 | .67 | .80 |
| misses | .25 | .35 | .45 | .50 | .60 |
| **set now** | **.57** | **.53** | **.65** | **.65** | **.76-.78** |

After Monday, replace the average with the row that happened.

**Returnees changed** (start % GW16 to GW23; SG = SportsGambler table, updated 19 Dec 03:18, read through a page summary; FFS = team-news page):

| Player | Evidence | Now | Why |
|---|---|---|---|
| Joao Pedro | Alonso "optimistic", trained "really well"; FPL 75%; SG 21 Dec | 30 / 57 / 53 / 65 / 65 / 76 / 78 / 78 | weighted: starts / comes on / misses GW16 |
| Emmanuel Emegha | FFS "weeks"; FPL no date; SG 16 Jan | 0 / 0 / 0 / 5 / 10 / 20 / 30 / 35 | was .30 at GW18, before any source has them back |
| Jorrel Hato | FPL no date; SG 3 Jan | 0 / 0 / 0 / 5 / 10 / 14 / 15 / 15 | zero before GW19 |
| Maxence Lacroix | fit, unused since GW8 | 33 / 33 / 35 / 35 / 35 / 35 / 35 / 35 | removed the GW17-18 dip |
| Bukayo Saka | FPL 27 Dec; SG 30 Dec | 0 / 15 / 45 / 62 / 68 / 75 / 78 / 78 | started all 7 before injury, so settles .78 not .66 |
| Lewis Dunk | FPL no date; SG 26 Dec | 0 / 15 / 35 / 50 / 58 / 63 / 65 / 65 | slower start, same end level |
| Josh King | FPL 16 Jan; SG 23 Jan; FFS "medium to long term" | 0 / 0 / 0 / 0 / 0 / 0 / 20 / 42 | 13 straight starts; from GW22 |
| Oscar Bobb | FPL 16 Jan; SG 6 Feb | 0 / 0 / 0 / 0 / 0 / 5 / 12 / 18 | was .12 at GW20, before return |
| Emile Smith Rowe | trains; Arbeloa hints Boxing Day; FPL 75% | 2 / 12 / 22 / 32 / 38 / 40 / 40 / 40 | no minutes this season, slower ramp |
| Hugo Larsson | trains; Arbeloa hints Boxing Day; FPL 75% | 2 / 12 / 14 / 12 / 10 / 10 / 10 / 10 | squad player; .30 was too high first match back |
| Oli McBurnie | club 3-4 weeks at least; SG 16 Jan | 0 / 0 / 0 / 0 / 10 / 50 / 80 / 95 | ramp one match later |
| Elliot Stroud | FPL no date; SG 16 Jan | 0 / 0 / 0 / 0 / 10 / 40 / 65 / 75 | ramp one match later |
| Ryan Gravenberch | FPL no date; SG 2 Jan; Sports Mole possible 26 Dec | 0 / 0 / 3 / 10 / 20 / 28 / 32 / 32 | was .29 at GW17 |
| Leny Yoro | FPL no date; SG 2 Jan | 0 / 0 / 5 / 20 / 30 / 38 / 42 / 42 | 8 straight starts; was flat .23 |
| Tino Livramento | FPL no date; SG 3 Jan | 0 / 0 / 0 / 15 / 35 / 48 / 55 / 55 | was .29 at GW18 |
| James McAtee | FPL and SG 2 Jan | 0 / 0 / 0 / 28 / 44 / 72 / 80 / 80 | started first 12; slightly slower |
| Granit Xhaka | FFS: setback; FPL no date; SG 16 Jan | 0 / 0 / 0 / 5 / 15 / 45 / 70 / 80 | was .44 at GW18, .79 at GW20 |
| Enzo Le Fee | FFS "closing in"; FPL 50% | 2 / 40 / 60 / 72 / 75 / 78 / 78 / 78 | started first 12, so settles .78 not .61 |
| Chemsdine Talbi | club 2-4 weeks; FPL and SG 16 Jan | 0 / 0 / 0 / 5 / 20 / 45 / 55 / 60 | slightly later |
| Haji Wright | FPL no date (match fitness); SG 2 Jan | 0 / 0 / 5 / 20 / 28 / 30 / 30 / 30 | was .15 at GW17 |
| Taiwo Awoniyi | FPL no date; SG now 27 Feb (was 16 Jan) | 0 / 0 / 0 / 0 / 0 / 8 / 15 / 20 | cut |
| Nathan Collins | FPL 26 Dec; SG 2 Jan | 0 / 0 / 3 / 8 / 11 / 11 / 11 / 11 | zero at GW17 |
| Jannik Schuster | FPL no date; SG 20 Feb | 0 / 0 / 0 / 0 / 0 / 0 / 0 / 0 | zero |
| Tosin Adarabioyo | FPL no date; SG 17 Jan | 0 / 0 / 0 / 0 / 0 / 5 / 10 / 10 | zero until GW21 |

**Reviewed, not deliberately changed:** Lindelöf (2 Jan), Goretzka (16 Jan), Mitchell (27 Dec), Sarr and Q. Timber (early Jan), Giles (26 Dec), Exequiel Palacios (SG 26 Dec), Okafor (29 Dec-1 Jan), van Dijk, Mitoma, Sadiki, Ballard, Isidor, Hackney, Lisandro Martínez, Cunha, De Ligt, Williams-Barnett, Murillo (ban ends 27 Dec).

**Role fixes (GW17 on):** Diomande .21 → .68 / Milenković .82 → .35 (Diomande started GW13-15, Milenković none); Thiaw .64 → .85 (Schär, Botman down); Neto .67-.45 → .80-.70; Szoboszlai .60 → .80; Guéhi .72 → .88 / Dias 1.0 → .80. GW16 unchanged for every player. Sets `gw16_sets11.py`; check 0 failures; 156 tests pass.
