# Roster lookup before the replay

The [first runner](https://github.com/sa6ag9/vesuvius-growpatch/commit/b94dd357c2e4879787f36a53d094165cd33a537b) stopped before queuing its first cube. The historical score table uses the pair (case, corner) as one field of its lookup key. The new caller treated the pair as two fields and raised KeyError. No case ran. Correct only that indexing expression and verify all 462 assigned keys before restarting. The plan, rankings, operators, forecast file, underlying data and scoring criteria are unchanged.
