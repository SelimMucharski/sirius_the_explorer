std_msgs/Header header

uint8 SEARCH = 0
uint8 APPROACH = 1
uint8 VERIFY = 2
uint8 REPORT = 3
uint8 DONE = 4
uint8 TIMEOUT = 5
uint8 IMMOBILIZED = 6
uint8 state

string strategy
uint8 reports
float64 elapsed
float64 belief_mass
float64 belief_entropy
float64 belief_mass_unseen
float64 belief_mass_hidden
float64 coverage
string detail
