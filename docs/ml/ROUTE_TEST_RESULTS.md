# Route test results

Generated 2026-11-30 04:57 by `python main.py verify-routes`.

**150 of 150 trips passed** (10 named, 140 random; departure 2026-11-30 18:00).

- Planning time: median 1.4 s, slowest 7.2 s
- Largest overlap between two routes of a trip: median 62%, 90th percentile 85%, maximum 94%
- Eco route burns less fuel than Fastest on 73 of 150 trips (best saving 23.0%). On the others no clearly different route found by the planner saves fuel over the fastest, and the app says so.

## Named trips

| Trip | Route | km | min | fuel L | CO2 kg | signals | shared with fastest | via |
|---|---|---|---|---|---|---|---|---|
| Majestic → Electronic City (small) | fastest | 20.47 | 61.2 | 1.839 | 4.319 | 21 | 100% | Electronic City Flyover, Doctor M H Marigowda Road |
| Majestic → Electronic City (small) | eco | 19.78 | 63.7 | 1.823 | 4.279 | 25 | 51% | Hosur Road, Doctor M H Marigowda Road |
| Majestic → Electronic City (small) | balanced | 20.50 | 65.9 | 1.894 | 4.447 | 21 | 62% | Electronic City Flyover, Hosur Road |
| Indiranagar → Whitefield (hybrid) | fastest | 14.26 | 55.8 | 0.949 | 2.228 | 12 | 100% | Varthur Road, HAL Old Airport Road |
| Indiranagar → Whitefield (hybrid) | eco | 14.12 | 56.8 | 0.947 | 2.222 | 13 | 81% | Varthur Road, Suranjandas Road |
| Indiranagar → Whitefield (hybrid) | balanced | 14.58 | 59.9 | 0.993 | 2.330 | 14 | 76% | Varthur Road, HAL Old Airport Road |
| Koramangala → Hebbal (suv) | fastest | 15.50 | 66.5 | 3.458 | 8.119 | 20 | 100% | JC Nagar Main Road, Nandi Durga Road |
| Koramangala → Hebbal (suv) | eco | 14.96 | 68.9 | 3.374 | 7.922 | 25 | 0% | Hosur Road, Jayamahal Road |
| Koramangala → Hebbal (suv) | balanced | 15.18 | 69.6 | 3.485 | 8.182 | 19 | 46% | Shampura Main Road, Lower Agaram Road |
| Jayanagar → MG Road (small) | fastest | 7.03 | 33.7 | 0.854 | 2.005 | 15 | 100% | Residency Road, Kengal Hanumanthaiah Road |
| Jayanagar → MG Road (small) | eco | 7.34 | 34.4 | 0.906 | 2.128 | 16 | 5% | Rashtriya Vidyalaya Road, Kasturba Road |
| Jayanagar → MG Road (small) | balanced | 7.72 | 35.9 | 0.958 | 2.250 | 15 | 5% | Kasturba Road, JC Road |
| MG Road → Indiranagar (hybrid) | fastest | 5.38 | 24.2 | 0.394 | 0.925 | 9 | 100% | Mahatma Gandhi Road, Chinmaya Mission Hospital Road |
| MG Road → Indiranagar (hybrid) | eco | 5.65 | 27.6 | 0.423 | 0.993 | 10 | 74% | Mahatma Gandhi Road, Chinmaya Mission Hospital Road |
| MG Road → Indiranagar (hybrid) | balanced | 6.06 | 33.3 | 0.463 | 1.087 | 9 | 20% | Mahatma Gandhi Road, Sai Baba Mandira Road |
| Yeshwanthpur → Marathahalli (suv) | fastest | 27.24 | 75.1 | 4.739 | 11.126 | 13 | 100% | Outer Ring Road, Tumkur Road |
| Yeshwanthpur → Marathahalli (suv) | eco | 21.22 | 82.6 | 4.459 | 10.470 | 30 | 0% | Suranjandas Road, Varthur Road |
| Yeshwanthpur → Marathahalli (suv) | balanced | 21.66 | 85.4 | 4.580 | 10.755 | 29 | 0% | HAL Old Airport Road, Varthur Road |
| Banashankari → Koramangala (small) | fastest | 11.94 | 41.3 | 1.184 | 2.779 | 22 | 100% | Outer Ring Road, Marenahalli Road |
| Banashankari → Koramangala (small) | eco | 13.36 | 42.8 | 1.255 | 2.947 | 22 | 39% | Outer Ring Road, Bannerghatta Road |
| Banashankari → Koramangala (small) | balanced | 12.04 | 45.2 | 1.279 | 3.003 | 18 | 15% | Doctor M H Marigowda Road, Kathriguppe Main Road |
| Yelahanka → Majestic (hybrid) | fastest | 16.62 | 49.1 | 1.069 | 2.511 | 10 | 100% | Bellary Road, Sheshadripuram Main Road |
| Yelahanka → Majestic (hybrid) | eco | 16.55 | 58.0 | 1.086 | 2.549 | 13 | 71% | Bellary Road, Service Road |
| Yelahanka → Majestic (hybrid) | balanced | 17.37 | 59.1 | 1.183 | 2.778 | 19 | 17% | Bellary Road, Dr. CV Raman Road |
| Electronic City → Whitefield (suv) | fastest | 27.48 | 77.7 | 4.631 | 10.873 | 22 | 100% | Outer Ring Road, Hosur Road |
| Electronic City → Whitefield (suv) | eco | 23.11 | 87.6 | 4.852 | 11.393 | 5 | 15% | SH271, Varthur - Sarjapur Road |
| Electronic City → Whitefield (suv) | balanced | 26.62 | 87.2 | 5.042 | 11.838 | 11 | 50% | Outer Ring Road, Varthur Road |
| Hebbal → Jayanagar (small) | fastest | 14.31 | 58.8 | 1.613 | 3.788 | 22 | 100% | Bellary Road, Rashtriya Vidyalaya Road |
| Hebbal → Jayanagar (small) | eco | 14.87 | 68.9 | 1.781 | 4.181 | 22 | 0% | JC Nagar Main Road, Queen's Road |
| Hebbal → Jayanagar (small) | balanced | 15.86 | 64.7 | 1.782 | 4.184 | 15 | 36% | Bellary Road, Sheshadripuram Main Road |

## Sample directions: Majestic → Electronic City, fastest route

1. Head south on Gubbi Thotadappa Road (161 m)
2. Turn right onto Tank Bund Road (26 m)
3. Turn left onto Cottonpete Main Road (1658 m)
4. Keep right (247 m)
5. Turn right onto Krishna Rajendra Road (22 m)
6. Turn left (90 m)
7. Continue onto Kalasipalya Main Road (208 m)
8. Keep left onto Arumugam Mudaliar Road (662 m)
9. Continue straight onto H. Siddaiah Road (472 m)
10. Turn right onto Lalbagh Road (142 m)
11. Continue straight onto Lalbagh Fort Road (630 m)
12. At the roundabout, take the 2nd exit onto Lalbagh Fort Road (484 m)
13. Continue onto Dr. M H Marigowda Road (1407 m)
14. Keep right onto Dairy Circle Flyover (525 m)
15. Continue onto Doctor M H Marigowda Road (1288 m)
16. Continue onto Hosur Road (727 m)
17. Keep right onto Madiwala Underpass (337 m)
18. Continue onto Hosur Road (544 m)
19. Continue onto Silk Board Flyover (540 m)
20. Continue onto Hosur Road (702 m)
21. Keep right onto Electronic City Flyover (8335 m)
22. Keep right to stay on Electronic City Flyover (687 m)
23. Continue onto SH271 (597 m)
24. Your destination is on the right (0 m)

Times, fuel and CO2 are estimates from the project's models, not measurements.
