# import math
# import numpy as np 
# import matplotlib.pyplot as plt 
#
# n = 10 # Number of qubits
# k = 4  # Number of gates that act on single qubit 
# # Number of pooling params 
# p_selection= 0  
# p_mod_a = 2 
# p_mod_b_c = 4
# d = 1  # Number of qubits being traced out after 1 pooling stage 
# L = 21 # Number of repeated variational layer 
#
# upper_bound_partial = math.floor((n-1)/d)
# upper_bound_std     = math.ceil(math.log2(n))
#
# # NOTE : Data Re-uploading
#
# x_datareupload = np.arange(1, L, 1)
# y_datareupload = k*x_datareupload*n 
#
# # NOTE : Partial
# x_part = np.linspace(1, upper_bound_partial, 100)
# y_pooling_partial_selection = -(k*d*(x_part**2))/2+x_part*(k*n+(k*d)/2+p_selection*d)
# y_pooling_partial_mod_a = -(k*d*(x_part**2))/2+x_part*(k*n+(k*d)/2+p_mod_a*d)
# y_pooling_partial_mod_b_c = -(k*d*(x_part**2))/2+x_part*(k*n+(k*d)/2+p_mod_b_c*d)
#
# remain_partial = None
# if upper_bound_std < L: 
#     remain_partial = np.arange(upper_bound_partial, L, 1)
#
# # NOTE : Std
# std_points_selection = []
# std_points_mod_a = []
# std_points_mod_b_c = []
# for x_std in range(1, upper_bound_std+1): 
#     # sum_ = math.ceil(n)
#     sum_ = 0
#     for i in range(1, x_std): 
#         sum_ += math.ceil(n/(math.pow(2, i-1)))
#     y_pool_std = k*sum_ + p_selection*(n-math.ceil(n/(math.pow(2, L))))
#     std_points_selection.append((x_std, y_pool_std))
# std_points_selection = np.array(std_points_selection)
#
# for x_std in range(1, upper_bound_std+1): 
#     # sum_ = math.ceil(n)
#     sum_ = 0
#     for i in range(1, x_std): 
#         sum_ += math.ceil(n/(math.pow(2, i-1)))
#     y_pool_std = k*sum_ + p_mod_a*(n-math.ceil(n/(math.pow(2, L))))
#     std_points_mod_a.append((x_std, y_pool_std))
# std_points_mod_a = np.array(std_points_mod_a)
#
# for x_std in range(1, upper_bound_std+1): 
#     # sum_ = math.ceil(n)
#     sum_ = 0
#     for i in range(1, x_std): 
#         sum_ += math.ceil(n/(math.pow(2, i-1)))
#     y_pool_std = k*sum_ + p_mod_b_c*(n-math.ceil(n/(math.pow(2, L))))
#     std_points_mod_b_c.append((x_std, y_pool_std))
# std_points_mod_b_c = np.array(std_points_mod_b_c)
#
# remain_std=None 
# if upper_bound_std < L: 
#     remain_std = np.arange(upper_bound_std, L, 1)
#
# # NOTE : Plot
# plt.plot(x_datareupload, y_datareupload, label="Data Re-uploading")
#
# plt.plot(x_part, y_pooling_partial_selection, color="red", label="Pooling Partial (Selection)")
# plt.plot(x_part, y_pooling_partial_mod_a, linestyle="--", color="red", label="Pooling Partial (Mod-A)") 
# plt.plot(x_part, y_pooling_partial_mod_b_c, linestyle=":", color="red", label="Pooling Partial (Mod-B/C)") 
#
# if remain_partial is not None: 
#     remain_y_partial_selection = -(k*d*(upper_bound_partial**2))/2+upper_bound_partial*(k*n+(k*d)/2+p_selection*d)
#     remain_y_partial_selection = np.array([remain_y_partial_selection]*len(remain_partial))
#
#     remain_y_partial_mod_a = -(k*d*(upper_bound_partial**2))/2+upper_bound_partial*(k*n+(k*d)/2+p_mod_a*d)
#     remain_y_partial_mod_a = np.array([remain_y_partial_mod_a]*len(remain_partial))
#
#     remain_y_partial_mod_b_c = -(k*d*(upper_bound_partial**2))/2+upper_bound_partial*(k*n+(k*d)/2+p_mod_b_c*d)
#     remain_y_partial_mod_b_c = np.array([remain_y_partial_mod_b_c]*len(remain_partial))
#
#     plt.plot(remain_partial, remain_y_partial_selection, color="red")
#     plt.plot(remain_partial, remain_y_partial_mod_a, linestyle="--", color="red")
#     plt.plot(remain_partial, remain_y_partial_mod_b_c, linestyle=":", color="red")
#
# plt.plot(std_points_selection[:,0], std_points_selection[:,1], color="green", label="Pooling Standard (Selection)")
# plt.plot(std_points_mod_a[:,0], std_points_mod_a[:,1], linestyle = "--" , color="green", label="Pooling Standard (Mod-A)")
# plt.plot(std_points_mod_b_c[:,0], std_points_mod_b_c[:,1], linestyle = ":" , color="green", label="Pooling Standard (Mod-B/C)")
# if remain_std is not None: 
#     sum_ = 0 
#     for i in range(1, upper_bound_std): 
#         sum_ += math.ceil(n/(math.pow(2, i-1)))
#     remain_y_std_selection = k*sum_ + p_selection*(n-1)
#     remain_y_std_selection = np.array([remain_y_std_selection]*len(remain_std))
#
#     sum_ = 0 
#     for i in range(1, upper_bound_std): 
#         sum_ += math.ceil(n/(math.pow(2, i-1)))
#     remain_y_std_mod_a = k*sum_ + p_mod_a*(n-1)
#     remain_y_std_mod_a = np.array([remain_y_std_mod_a]*len(remain_std))
#
#     sum_ = 0 
#     for i in range(1, upper_bound_std): 
#         sum_ += math.ceil(n/(math.pow(2, i-1)))
#     remain_y_std_mod_b_c = k*sum_ + p_mod_b_c*(n-1)
#     remain_y_std_mod_b_c = np.array([remain_y_std_mod_b_c]*len(remain_std))
#
#     plt.plot(remain_std, remain_y_std_selection, color="green")
#     plt.plot(remain_std, remain_y_std_mod_a, linestyle="--", color="green")
#     plt.plot(remain_std, remain_y_std_mod_b_c, linestyle=":", color="green")
#
# plt.xlabel("Number of layers")
# plt.ylabel("Number of quantum parameters")
# plt.xticks(range(1, L))
# plt.grid(True, color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
# plt.legend()
# plt.savefig('parameters_growth.png', dpi=300, bbox_inches='tight')
# plt.show()

import numpy as np
import matplotlib.pyplot as plt

n = 10
k = 4
r = 3
d = 1
L = 9

p_selection = 0
p_mod_a = 2
p_mod_b_c = 4


def pooling_count(n, k, r, p, strategy, d=1):
    active = n
    total = 0
    counts = []

    while active > 1:
        if strategy == "partial":
            removed = min(d, active // 2)
        elif strategy == "standard":
            removed = active // 2
        else:
            raise ValueError("Invalid pooling strategy")

        total += k * active + p * removed
        active -= removed

        counts.append(total + r * active)

    return np.array(counts)


x_datareupload = np.arange(1, L + 1)
y_datareupload = k * n * x_datareupload + r * n

pooling_types = [
    ("Selection", p_selection, "-"),
    ("Mod-A", p_mod_a, "--"),
    ("Mod-B/C", p_mod_b_c, ":"),
]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.plot(
    x_datareupload,
    y_datareupload,
    color="blue",
    linewidth=1.8,
    label="Data Re-uploading"
)

for name, p, linestyle in pooling_types:
    y = pooling_count(n, k, r, p, "partial", d)
    x = np.arange(1, len(y) + 1)

    ax.plot(
        x, y,
        color="red",
        linestyle=linestyle,
        linewidth=1.8,
        label=f"Partial Pooling ({name})"
    )

for name, p, linestyle in pooling_types:
    y = pooling_count(n, k, r, p, "standard")
    x = np.arange(1, len(y) + 1)

    ax.plot(
        x, y,
        color="green",
        linestyle=linestyle,
        linewidth=1.8,
        label=f"Standard Pooling ({name})"
    )

ax.set_xlabel(r"Number of stages ($L$)")
ax.set_ylabel("Forward-used quantum parameters")

ax.set_xticks(range(1, L + 1))
ax.set_ylim(bottom=0)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.grid(alpha=0.2, linestyle="--")
ax.legend(frameon=False, fontsize=9)

fig.tight_layout()

fig.savefig(
    "parameters_growth.png",
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    "parameters_growth.pdf",
    bbox_inches="tight"
)

plt.show()
