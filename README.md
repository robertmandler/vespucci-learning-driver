# Learning driver, first try

A project by Robert Mandler, built with Claude. I directed the work and made the calls; Claude wrote the code and ran the experiments.

![Scores of each driver on unseen courses](docs/scores.svg)

The final exam (`score.py`) drives a second, harder simulator, `Basic_Driver_1`, which is not in this repository.

**24 December 2026.** A small network that learns to drive by trying, over and over, on a simple practice truck. Written from scratch for Vespucci. **Everything here is a pretend truck on a computer. Nothing has driven yet.**

No code, settings or trained drivers from goatracer.ai are in here. Robert, 24 December: "do not take his code."

## The files
| File | What it is |
|---|---|
| `practice_truck.py` | Hundreds to thousands of simple pretend trucks at once, with our truck's sizes. Hills and people walking across. Speeds, brakes and steering delay are guesses, so every truck gets different ones |
| `learn.py` | The learning. The math is worked out by hand, so the laptop needs nothing new installed. The same file runs on PyTorch, on the laptop and, since the evening of 24 December, on an RTX 4090 graphics card with the same answers |
| `test_learn.py` | 13 checks, most with a wrong version that must fail |
| `score.py` | The final exam: drives the harder pretend truck in `Basic_Driver_1`, with its lidar, hills and stop gate. Can send people across too. Made for version 2; the one for version 1 is in its own folder |
| `baseline.py` | Scores the hand-written driver on the same courses |
| `compare.py` | Puts the two drivers side by side |
| `pack.py` | Packs the code as text for another computer. `results/paste_this.txt` is the version that works there: many short lines, pasted with the terminal's own Edit menu. One long line got scrambled |
| `bring_home.py` | Turns a driver that came back as text on the clipboard into a file again, and checks its fingerprint |
| `check_helper.py` | Checks the straighten-the-wheels helper: off, on, and wrong on purpose |
| `big_run.py` | For the big computer: first checks that the graphics card gives the same answers as the laptop, then trains. Run on an RTX 4090 on 24 December: the card agreed with the laptop, and the wrong version was caught |
| `run_stage.sh` | Carries on a training run on the laptop until a set time, and starts it again if it stops |
| `why_missed.py` | Sorts the failed practice tries by what went wrong |
| `learned_to_stand_still\`, `people_walked_into_it\`, `one_look_back\`, `before_the_rules\`, `big_first_lesson\` | Runs spoiled by a fault, kept. Each has a note saying which |
| `ghost_fix_not_used\` | A change to the hand-written driver that did not help |
| `v1_flat_ground\` | Version 1, kept: flat ground, nobody about |

## The number that means better
Courses finished clean, out of 24 that neither driver had seen (numbers 2000 to 2023, layout 5, one lap).
**Hand-written driver: 11 of 24. It touched nothing and parked itself on the other 13**, mostly at slopes its rules call too steep.

## What version 1 showed
Trained about 9 minutes on the laptop, on flat ground.

| Driver | 24 courses, clean | Touched | Seconds a lap, on the 8 both finished |
|---|---|---|---|
| Hand-written | **11** | 0 | 52 |
| Learned, **every old safety rule in charge** | **10** | 0 | 71 |

With no rules but the stop gate it finished 23 of 24, at 34 seconds a lap, **and touched something once**.

**The 23 of 24 is not a win.** It went down slopes the rules forbid. The pretend truck forgives that. A real one might not stop, or might roll over, and this pretend truck can not roll over. A quick guard first gave 7 of 8, but that guard had left out several of the old rules.

So learning on flat ground did not beat the hand-written driver. What stops the truck on hills is the steepness rule, and only the brake test on the real truck can say whether that rule may be eased.

## Version 2
Hills up to about 13 degrees of slope setting, up to two people walking about near each truck. It is told its beams now and one decision ago, its own tilt, and how steep the course is ahead.

The first training run stopped at 1:15 PM on 24 December because the laptop ran out of memory: too many jobs at once. `learn.py` can now carry on from a saved driver.

**The second run learned to stand still.** The practice score counted a try as clean if nothing was touched, so not moving scored best: 24.5 m a try fell to 9.7 m while clean tries rose from 125 to 203. That run is kept in `learned_to_stand_still\`. Since 1:35 PM a practice try only counts if it touched nothing **and** covered 45 m in 45 seconds. A driver that never moves now scores 0 of 242.

A third run was stopped after 75 rounds: practice people walked into the side of the moving truck and it was blamed for it. That run is kept in `people_walked_into_it\`. They now turn back near the truck, as in the final exam.

**Its eyes were half shut until 2:59 PM.** The trainer looked at the course twice in a row, so the "earlier picture" was always the same as the present one, and it could not tell which way people were walking. Every hills-and-people run before version 6 had this. Now time only passes in the earlier picture when the truck moves, and a standing check guards it. The earlier picture is 5 decisions back, just under half a second.

Two more changes the same afternoon. Touching something now costs three times as much once it can drive, because it was bumping things at walking speed. And the push to keep its steering a little random was taken off for version 7, which lifted practice from about 72 to about 77 in 100.

PyTorch 2.16.0 was installed on 24 December, with Robert's OK, in its own folder `C:\Users\willa\Vespucci_PyTorch`. It gives the same answers as the laptop's own math and is nearly twice as fast here.

## Evening of 24 December: the truck trapped with its wheels turned
After the speed rule went into practice, the driver was still slow in the real test. Replaying one course step by step showed why. From a standstill the truck can only trust the ground straight ahead, about its own width. The driver asked for a hard turn, the rules refused because that ground was unseen, and it sat there.

Two causes, both fixed in practice. The driver's steering output had drifted past the end of its scale, where small changes do nothing, so it could not learn its way out. And practice let it trust ground it had not seen. That gave **version 10**, trained on the laptop.

**The helper.** `score.py` has a mode called `helped`. When the rules refuse a turn because the ground there is unseen, the wheels come straighter a step at a time until the rules let the truck roll. **The rules themselves do not change.**

| Finished clean, all rules on, nobody about | Hand-written | Version 10 | Version 10 with the helper |
|---|---|---|---|
| Courses 2000 to 2023 | 11 | 12 | **14** |
| Courses 3000 to 3023 | 13 | 12 | 13 |
| Courses 4000 to 4023, unused until the helper was finished | 12 | not run | **15** |
| Total of 72 | **36** | | **42** |

Nothing was touched in any of these runs. Course by course, the learned driver finished 8 the hand-written one missed, and missed 2 it finished. **That could still be partly luck** (about 1 chance in 9). It is also slower: about 65 seconds a lap against 55, on courses both finished. The helper was built while looking at courses 2007 and 3009, so the 4000 set is the fair one. Of the 30 it missed, 29 ended at "too steep to go down".

**With people walking across** (courses 2000 to 2023): 11 of 24 with the helper, 6 without, hand-written 9. 161 people were sent and nobody was hit. It finished 4 the hand-written driver missed and missed 2 it finished, so that is not proof either.

## The big computer
A friend's RTX 4090, 66 minutes on 24 December, our own code only. It trained 8,192 trucks at once and reached in 37 seconds what took the laptop hours.

**It did not make a better driver.** The first one was better in practice and worse in the real test (8 of 24, version 10 got 12), because it stood with its wheels turned far more often: on courses 3000 to 3023 that cost it 6 courses, against 1 for version 10. It was stopped early and the lesson was changed: standing with the wheels turned now costs, and it stands a moment at the start as in the real test.

Picking round, courses 5000 to 5023, helper on: **version 10 finished 16**, the two drivers from the changed lesson 15 and 12. Version 10 stays the pick. It is saved again as `results/BEST_so_far.npz`. More computer time is not what is holding this back; how closely practice matches the real test is.

## The final exam with people walking across
Same 24 courses, up to 240 seconds a lap. **Hand-written driver: 9 of 24, nobody hit, 129 people sent.** With nobody about it is 11 of 24, as before. An earlier 7 of 24 was on a shorter clock that cut some laps off.

## Scores of the hills-and-people drivers
Real test, 24 courses no driver had seen, **every safety rule on**. Nobody was hit and nothing was touched in any row.

| Driver | Nobody about | People crossing |
|---|---|---|
| Hand-written | **11** | **9** |
| Version 4, before its eyes were fixed | 8 | 6 |
| Version 6, eyes fixed | 9 | 8 |
| Version 7, less random steering | 8 | 6 |
| **Version 10**, both practice faults fixed | 12 | 6 |
| **Version 10 with the helper** | **14** | **11** |
| Big computer, first lesson | 8 | 4 |
| Big computer, changed lesson, first driver | 12 | not run |

One course either way is too close to call. In both tests of version 6, 8 of the 24 trucks parked at a downhill the rules call too steep. That rule rests on a guess about brake grip. Only a brake test on the real truck can settle it.

## Why better practice did not mean a better test
Version 7 was the best in practice (76 of 100 fresh tries, version 6 got 70) and no better in the real test. On the courses that were not too steep it did not crash or give up. It stood still 40 to 60 seconds a lap, against about 2 for the hand-written driver, and ran out of time.

The safety rules trace where its steering would take the truck and allow only a speed that can stop short of anything in the way, with room to spare. Practice had no such rule, so it learned to aim closer than the rules allow. **Since 5:35 PM on 24 December that rule is in the practice truck too**, taken from our own driver, and there are about as many people about as in the real test. With the rule in force, practice scores versions 4, 6 and 7 the same (89 of 100), which fits the real test. A standing check compares the rule with the hand-written driver's own sum.

Practice scores before and after this change can not be compared: a try now counts at 30 m, not 45, because the rule makes everybody slower.

## Found on the way, not solved
**A person who walks away can stay in the truck's map.** If they pass close under the nose, the truck never sees that ground empty again, so it can stay parked. It is a nuisance, not a danger. A fix was tried the same day: 4 of 24 finished with it, 7 of 24 without on the same short clock, so it was taken out and `driver.py` is back exactly as it was. The test meant to show whether the fix could forget a person who stayed put did not work: a driver made wrong on purpose passed it too.
