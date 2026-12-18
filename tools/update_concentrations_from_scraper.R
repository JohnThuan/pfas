# Update only the concentration cells of a hand-extracted workbook from a scraper extraction.
# Everything else in your workbook (coordinates, names, dates, notes, other sheets) is left untouched.
#
#   gold workbook  : your sheet (e.g. Petre_et_al_2022_North_Carolina.xlsx, sheet "Global Data Template")
#   scraper output : <paper>_PFASDATA.csv from pfas_scraper (non-detects already written as "<limit")
#   result         : a NEW workbook "<name>_updated.xlsx" next to the scraper output + a change log CSV
#
# Rows are matched on site name + sample date + matrix (water, solid, biota) and unit, replicates in order. A cell changes only where the scraper
# has a value; where the scraper is blank, your value stays. Review the change log before using the file.

library(readxl)
library(openxlsx)   # install.packages("openxlsx") if missing
library(dplyr)

# ---- helpers ----
normalize_site_name <- function(x) {
  x <- sub("^(\\d+)\\.0$", "\\1", trimws(as.character(x)))           # Excel stores site 1 as 1.0
  x <- toupper(gsub("[\\s_()\\[\\]#.\\-]+", "", x, perl = TRUE))
  sub("^(SITES?|STATIONS?|STNS?|STS?|SAMPLES?|POINTS?|PTS?|S)(?=[0-9])", "", x, perl = TRUE)
}
strip_date_suffix <- function(x) sub("_\\d{4}-\\d{2}-\\d{2}( \\d{1,2}:\\d{2})?(_r\\d+)?$", "", x)
parse_sample_date <- function(x) {
  x <- trimws(as.character(x))
  out <- as.Date(rep(NA_character_, length(x)))
  serial <- grepl("^\\d{5}(\\.\\d+)?$", x)                            # Excel serial number
  out[serial] <- as.Date(floor(as.numeric(x[serial])), origin = "1899-12-30")
  iso <- grepl("^\\d{4}-\\d{2}-\\d{2}", x)
  out[iso] <- as.Date(substr(x[iso], 1, 10))
  mdy <- !serial & !iso & grepl("^\\d{1,2}/\\d{1,2}/\\d{4}", x)
  out[mdy] <- as.Date(sub(" .*", "", x[mdy]), format = "%m/%d/%Y")
  out
}
# Water and sediment from one site and day are different samples. Broad classes, so that "Waste Water Effluent"
# still matches an older "Waste Water (Unsepecified)" and a bay called Surface Water still matches Ocean_Marine_or_Sea.
matrix_class <- function(x) case_when(
  grepl("sediment|soil", x, ignore.case = TRUE) ~ "solid",
  grepl("fish|tissue|biota", x, ignore.case = TRUE) ~ "biota",
  grepl("^other$", trimws(x), ignore.case = TRUE) ~ "other",
  TRUE ~ "water")
normalize_unit <- function(x) ifelse(is.na(x) | trimws(x) == "", NA, tolower(gsub("\\s+", " ", trimws(x))))
is_blank <- function(x) is.na(x) | trimws(x) == ""
same_value <- function(a, b) {   # "1.1" and "1.1000000000000001" (Excel's stored double) are the same number
  na <- suppressWarnings(as.numeric(a)); nb <- suppressWarnings(as.numeric(b))
  both_numbers <- !is.na(na) & !is.na(nb)
  ifelse(both_numbers, abs(na - nb) <= 1e-9 * pmax(abs(na), abs(nb), 1e-12), !is.na(a) & !is.na(b) & a == b)
}
as_cell_value <- function(x) { n <- suppressWarnings(as.numeric(x)); if (!is.na(n)) n else x }

# ---- inputs ----
gold_path    <- "data_src/Data + Data Sources/Petre_et_al_2022_North_Carolina.xlsx"
gold_sheet   <- "Global Data Template"
scraper_path <- "output_gold/Petre_et_al_2022_PFASDATA.csv"
date_col     <- "Sample Date (MM/DD/YYY)"

updated_path <- file.path(dirname(scraper_path), sub("\\.xlsx$", "_updated.xlsx", basename(gold_path)))
changes_path <- sub("\\.xlsx$", "_changes.csv", updated_path)

# ---- read (everything as text, so values are compared as printed) ----
gold <- read_excel(gold_path, sheet = gold_sheet, col_types = "text")
scraper <- read.csv(scraper_path, colClasses = "character", check.names = FALSE)

meta_cols <- c("Article (Author et al YYYY)", "Sample Name", "Sample Type", "Latitude", "Longitude",
               "Sampling Year", "Sampling Month", date_col, "Sample Time", "Analysis Method",
               "Streamflow (m3/s)", "Sampling Depth (m)", "Units", "pH", "TOC (mg/L)", "DOC (mg/L)",
               "Suspended Sediment")
compound_cols <- setdiff(intersect(names(gold), names(scraper)), c(meta_cols, "Water Body", "DOI"))

# ---- match rows: site + date, replicates in order ----
gold_keys <- gold |>
  mutate(gold_row = row_number(),
         site_key = normalize_site_name(`Sample Name`),
         date_key = parse_sample_date(.data[[date_col]]),
         matrix_key = matrix_class(`Sample Type`)) |>
  group_by(site_key, date_key, matrix_key) |> mutate(replicate = row_number()) |> ungroup() |>
  select(gold_row, site_key, date_key, matrix_key, replicate, gold_unit = Units)

scraper_keys <- scraper |>
  mutate(scraper_row = row_number(),
         site_key = normalize_site_name(strip_date_suffix(`Sample Name`)),
         date_key = parse_sample_date(.data[[date_col]]),
         matrix_key = matrix_class(`Sample Type`)) |>
  group_by(site_key, date_key, matrix_key) |> mutate(replicate = row_number()) |> ungroup() |>
  select(scraper_row, site_key, date_key, matrix_key, replicate, scraper_unit = Units)

row_pairs <- inner_join(gold_keys, scraper_keys, by = c("site_key", "date_key", "matrix_key", "replicate"))
unit_differs <- coalesce(normalize_unit(row_pairs$gold_unit) != normalize_unit(row_pairs$scraper_unit), FALSE)
if (any(unit_differs)) cat("NOT updated, units differ:", sum(unit_differs), "row(s), e.g.",
                           gold$`Sample Name`[row_pairs$gold_row[which(unit_differs)[1]]], "\n")
row_pairs <- row_pairs[!unit_differs, ]

# ---- decide each cell ----
cell_changes <- bind_rows(lapply(compound_cols, function(compound) {
  old <- gold[[compound]][row_pairs$gold_row]
  new <- scraper[[compound]][row_pairs$scraper_row]
  tibble(gold_row = row_pairs$gold_row, compound, old_value = old, new_value = new)
})) |>
  filter(!is_blank(new_value), !same_value(old_value, new_value)) |>
  # a bare "ND" (no limit printed) adds nothing over an existing censored entry like "<LOQ" or "NF": keep yours
  filter(!(toupper(new_value) == "ND" & grepl("^<|^(ND|NF|N\\.D\\.?|BDL)$", toupper(old_value)))) |>
  mutate(change = case_when(
    is_blank(old_value)                                     ~ "blank -> filled",
    suppressWarnings(as.numeric(old_value)) == 0 & grepl("^<|^ND$", new_value) ~ "0 -> non-detect",
    grepl("^(ND|NF|N\\.D\\.?|BDL)$|^<[A-Z]", toupper(old_value)) & grepl("^<[0-9.]", new_value) ~ "ND/<LOQ -> <limit",
    grepl("^<|^ND$", new_value)                             ~ "value -> non-detect (CHECK)",
    TRUE                                                    ~ "value changed (CHECK)"),
    sample_name = gold$`Sample Name`[gold_row],
    sample_date = gold[[date_col]][gold_row])

# ---- write: copy the workbook, overwrite only the changed concentration cells ----
wb <- loadWorkbook(gold_path)
for (i in seq_len(nrow(cell_changes))) {
  writeData(wb, gold_sheet, x = as_cell_value(cell_changes$new_value[i]),
            startCol = match(cell_changes$compound[i], names(gold)),
            startRow = cell_changes$gold_row[i] + 1, colNames = FALSE)   # +1 for the header row
}
saveWorkbook(wb, updated_path, overwrite = TRUE)
write.csv(cell_changes, changes_path, row.names = FALSE)

# ---- report ----
rows_with_data <- sum(rowSums(!is.na(gold[compound_cols])) > 0)
cat(sprintf("rows matched: %d of %d sample rows in your sheet (%d rows incl. empty ones; %d scraper rows)\n",
            nrow(row_pairs), rows_with_data, nrow(gold), nrow(scraper)))
print(count(cell_changes, change))
cat("unmatched sample rows keep their old values:", rows_with_data - n_distinct(row_pairs$gold_row), "\n")
checks <- filter(cell_changes, grepl("CHECK", change))
if (nrow(checks)) { cat("\nfirst cells to check:\n"); print(head(select(checks, sample_name, sample_date, compound, old_value, new_value), 15)) }
cat("updated workbook:", updated_path, "\nchange log:", changes_path, "\n")
