# Usage: Rscript bench_r.R FOLDER REPEATS
# Runs the Python library the way R users do, through the DecoFlex package.

arguments <- commandArgs(trailingOnly = TRUE)
folder <- arguments[1]
repeats <- as.integer(arguments[2])
problem <- scan(file.path(folder, "problem.txt"), quiet = TRUE)
names(problem) <- c("i", "j", "n", "m", "k", "alpha", "beta", "iterations",
                    "proportions", "scale_w")

read_matrix <- function(name, rows, cols) {
  path <- file.path(folder, paste0(name, ".bin"))
  if (!file.exists(path)) return(NULL)
  matrix(readBin(path, "double", rows * cols, endian = "little"),
         nrow = rows, byrow = TRUE)
}
as_frame <- function(m) if (is.null(m)) NULL else as.data.frame(m)

p <- as.list(problem)
x <- as_frame(read_matrix("x", p$i, p$j))
y <- as_frame(read_matrix("y", p$n, p$j))
z <- as_frame(read_matrix("z", p$i, p$m))
w <- read_matrix("w", p$i, p$k)
h <- read_matrix("h", p$k, p$j)
fixed_w <- as_frame(read_matrix("fixed_w", p$i, p$k))
known_w <- read_matrix("partial_w", p$i, p$k)
known_h <- read_matrix("partial_h", p$k, p$j)
values <- function(known) {
  if (is.null(known)) NULL else as_frame(ifelse(is.nan(known), 0, known))
}
mask <- function(known) if (is.null(known)) NULL else as_frame(!is.nan(known))
scale_w <- list("partial", "complete", "just_unknown", NULL)[[p$scale_w + 1]]
a <- read_matrix("a", p$n, p$k)
b <- read_matrix("b", p$k, p$m)

for (run in 0:repeats) { # the first run only warms up
  start <- proc.time()[["elapsed"]]
  result <- DecoFlex::run_complete_deconvolution(
    x_matrix = x, y_matrix = y, z_matrix = z, k = p$k,
    alpha = p$alpha, beta = p$beta, fixed_w = fixed_w,
    proportion_constraint_h = p$proportions == 1,
    partial_w_fixed = values(known_w), w_mask_fixed = mask(known_w),
    partial_h_fixed = values(known_h), h_mask_fixed = mask(known_h),
    scale_w_unfixed_col = scale_w,
    delta_threshold = 1e-300, max_iterations = p$iterations,
    initialized_w = w, initialized_h = h,
    initialized_a = a, initialized_b = b, verbose = FALSE)
  if (run > 0) cat("\nseconds", proc.time()[["elapsed"]] - start, "\n")
}
for (name in c("w", "h", "a", "b")) {
  if (file.exists(file.path(folder, paste0(name, ".bin")))) {
    writeBin(as.vector(t(as.matrix(result[[name]]))),
             file.path(folder, paste0("result_", name, ".bin")),
             endian = "little")
  }
}
