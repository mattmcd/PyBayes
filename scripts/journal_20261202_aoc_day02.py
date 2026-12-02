# %%
input_str = "vyovgovvvvoyggryoorvgovggoovovvyrvyoooyvorygogorooovrygyvovyvyvyroyovyoyvyorggyygyryoryyvgoooyoovyygvvorvvovgrvrvyoyroogooyyvygyvrvvgvvyvvyvvvvyroyvrooyyvoooogoyrogvrrrryryyyoygvvyoryvvvvoroyooygyogvvoyrvgryyoooryvyyvvvyogovyovovrrrvoyvogovgoovvgvrroooovyyvryyyvvgyogvrovygyyrvrvgvoyovgvvovrgoooooyyoooyvvovvyryoovoyvgvgrgvrvyorrvovogvrrovyooovyyyyorgygroyggrovgvyyoovoyooorgoryvryvyyvrgygyoyyyogryygoyoyoyoyovogyoyvyyoovvogyrovygooyooyrvvyoyoyvogvorvyrvvvgovryrvvgyryooooyovoyoyvyvoygvrygoovvryyrovvyoyyygvvoyvyygvrygrrvyvvoryoyovvvoygvrogovoovgvvvrrygvvooryrvovrvorvoyvovvgvvrryvyryoygvoryvyyvyvyyygyogvogvyyggyryyvvovoorgrryyvoyryvvvrgyrovooyrvovooygvooyvyvyyvgvvorvyvrgvoorroyyryvygorvyrooygvrvrorrvrvoyyorovyoyyyvyvogvvrygvvrvgyvrgoyvorvvovoyorroorgovyovvyyvooyoroyovvyoogyyoyryygyvvvooyyoovyrgggggvgryyvvvvoovyvoryggvyvrvovygrvvvovyoyyroyoovovyoogvroyyovyovvyyoyogyvyrvyvroovovoyooyyvvyrvorvyyyovovvoorvoryyrorgyorogryyovyvyyryvvgogoooooovorvoyyvgyoyoyvvgyoyoyygvyyogrgvryvovyyvygooorryyvyyroygoo"

# %%
col_order = 'roygbv'
n_col = len(col_order)

# %%
def col_dist(c, n):
    dist = col_order.index(n) - col_order.index(c)
    return dist if dist > 0 else n_col + dist

# %%
current_state = 'r'
total_dist = 0
for step in input_str:
    total_dist += col_dist(current_state, step)
    current_state = step

# %%
print(total_dist)

# %%
# Part 2 - rearrange program so that total distance is maximised
# Sort into rvbgyo order
sorted_col_order = 'rvbgyo'
sorted_input = ''.join(sorted(input_str, key=lambda x: sorted_col_order.index(x)))

# %%
current_state = 'r'
total_dist = 0
for step in sorted_input:
    total_dist += col_dist(current_state, step)
    current_state = step

# %%
print(total_dist)