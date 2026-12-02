suppressPackageStartupMessages({
    library(clusterProfiler)
    library(org.Hs.eg.db)
    library(ReactomePA)
    library(data.table)
    library(ggplot2)
})

outdir <- "results/enrichment/sensitivity"
figdir <- "figures/enrichment/sensitivity"

dir.create(outdir, recursive = TRUE,
           showWarnings = FALSE)

dir.create(figdir, recursive = TRUE,
           showWarnings = FALSE)

d <- fread(
    "results/integration/multiomics/integrated_gene_evidence.tsv"
)

mapping <- fread(
    "results/enrichment/mapping/unambiguous_mapping.tsv"
)

map_ids <- function(ids) {
    unique(as.character(
        mapping[ENSEMBL %in% ids, ENTREZID]
    ))
}

foreground <- unique(
    d[Shared_loss > 0 & clinical_sites > 0, gene_id]
)

backgrounds <- list(

    B1_original = unique(
        d[total_control_regions > 0, gene_id]
    ),

    B2_clinical_conditioned = unique(
        d[
            total_control_regions > 0 &
            clinical_sites > 0,
            gene_id
        ]
    ),

    B3_binding_conditioned = unique(
        d[Shared_loss > 0, gene_id]
    )
)

genes <- map_ids(foreground)

cat("\nBACKGROUND SENSITIVITY ANALYSIS\n")
cat("====================================\n")
cat("Foreground Ensembl:", length(foreground), "\n")
cat("Foreground Entrez:", length(genes), "\n")

summary_rows <- list()
all_results <- list()

for (nm in names(backgrounds)) {

    stopifnot(all(foreground %in% backgrounds[[nm]]))

    bg <- map_ids(backgrounds[[nm]])

    stopifnot(all(genes %in% bg))

    cat("\nBackground:", nm, "\n")
    cat("Ensembl genes:", length(backgrounds[[nm]]), "\n")
    cat("Entrez genes:", length(bg), "\n")

    fwrite(
        data.table(ENTREZID = bg),
        file.path(outdir, paste0(nm, "_universe.tsv")),
        sep = "\t"
    )

    analyses <- list(

        GO_BP = function() enrichGO(
            gene = genes,
            universe = bg,
            OrgDb = org.Hs.eg.db,
            keyType = "ENTREZID",
            ont = "BP",
            pAdjustMethod = "BH",
            pvalueCutoff = 1,
            qvalueCutoff = 1,
            minGSSize = 10,
            maxGSSize = 500,
            readable = TRUE
        ),

        GO_MF = function() enrichGO(
            gene = genes,
            universe = bg,
            OrgDb = org.Hs.eg.db,
            keyType = "ENTREZID",
            ont = "MF",
            pAdjustMethod = "BH",
            pvalueCutoff = 1,
            qvalueCutoff = 1,
            minGSSize = 10,
            maxGSSize = 500,
            readable = TRUE
        ),

        GO_CC = function() enrichGO(
            gene = genes,
            universe = bg,
            OrgDb = org.Hs.eg.db,
            keyType = "ENTREZID",
            ont = "CC",
            pAdjustMethod = "BH",
            pvalueCutoff = 1,
            qvalueCutoff = 1,
            minGSSize = 10,
            maxGSSize = 500,
            readable = TRUE
        ),

        KEGG = function() enrichKEGG(
            gene = genes,
            universe = bg,
            organism = "hsa",
            keyType = "ncbi-geneid",
            pAdjustMethod = "BH",
            pvalueCutoff = 1,
            qvalueCutoff = 1,
            minGSSize = 10,
            maxGSSize = 500,
            use_internal_data = FALSE
        ),

        Reactome = function() enrichPathway(
            gene = genes,
            universe = bg,
            organism = "human",
            pAdjustMethod = "BH",
            pvalueCutoff = 1,
            qvalueCutoff = 1,
            minGSSize = 10,
            maxGSSize = 500,
            readable = TRUE
        )
    )

    for (db in names(analyses)) {

        result <- tryCatch(
            analyses[[db]](),
            error = function(e) e
        )

        if (inherits(result, "error")) {

            summary_rows[[length(summary_rows) + 1]] <-
                data.table(
                    background = nm,
                    database = db,
                    foreground_genes = length(genes),
                    background_genes = length(bg),
                    returned_terms = NA_integer_,
                    significant_terms = NA_integer_,
                    status = conditionMessage(result)
                )

            next
        }

        tab <- if (is.null(result)) {
            data.table()
        } else {
            as.data.table(as.data.frame(result))
        }

        sig <- if (nrow(tab) > 0) {
            tab[!is.na(p.adjust) & p.adjust < 0.05]
        } else {
            data.table()
        }

        prefix <- paste(nm, db, sep = "_")

        fwrite(
            tab,
            file.path(outdir, paste0(prefix, "_all.csv"))
        )

        fwrite(
            sig,
            file.path(outdir, paste0(prefix, "_significant.csv"))
        )

        summary_rows[[length(summary_rows) + 1]] <-
            data.table(
                background = nm,
                database = db,
                foreground_genes = length(genes),
                background_genes = length(bg),
                returned_terms = nrow(tab),
                significant_terms = nrow(sig),
                status = "Completed"
            )

        if (nrow(tab) > 0) {

            tab[, background := nm]
            tab[, database := db]

            all_results[[length(all_results) + 1]] <- tab
        }

        cat(db, "| Significant:", nrow(sig), "\n")
    }
}

summary <- rbindlist(summary_rows)

fwrite(
    summary,
    file.path(outdir, "background_sensitivity_summary.csv")
)

cat("\nFINAL BACKGROUND SENSITIVITY SUMMARY\n")
print(summary)

if (length(all_results) > 0) {

    combined <- rbindlist(
        all_results,
        fill = TRUE
    )

    combined[, significant :=
        !is.na(p.adjust) & p.adjust < 0.05
    ]

    fwrite(
        combined,
        file.path(outdir, "all_background_results.tsv"),
        sep = "\t"
    )

    robustness <- combined[
        , .(
            backgrounds_returned = uniqueN(background),
            backgrounds_significant =
                uniqueN(background[significant]),
            significant_backgrounds = paste(
                sort(unique(background[significant])),
                collapse = ";"
            )
        ),
        by = .(database, ID, Description)
    ]

    setorder(
        robustness,
        -backgrounds_significant,
        database,
        ID
    )

    fwrite(
        robustness,
        file.path(outdir, "term_robustness.csv")
    )

    robust <- robustness[backgrounds_significant == 3]

    fwrite(
        robust,
        file.path(outdir, "robust_all_backgrounds.csv")
    )

    cat("\nTerms significant under all three backgrounds:",
        nrow(robust), "\n")

    print(head(robust, 20))
}

plot_data <- summary[status == "Completed"]

if (nrow(plot_data) > 0) {

    p <- ggplot(
        plot_data,
        aes(
            x = database,
            y = background,
            fill = significant_terms
        )
    ) +
        geom_tile(colour = "white") +
        geom_text(
            aes(label = significant_terms),
            size = 4
        ) +
        scale_fill_gradient(
            low = "#F2F2F2",
            high = "#31836B"
        ) +
        labs(
            title = "Enrichment sensitivity to background selection",
            x = NULL,
            y = NULL,
            fill = "Significant terms"
        ) +
        theme_minimal(base_size = 12)

    ggsave(
        file.path(figdir, "01_background_sensitivity.png"),
        p,
        width = 11,
        height = 5,
        dpi = 300
    )
}

capture.output(
    sessionInfo(),
    file = file.path(outdir, "R_session_info.txt")
)

cat("\nBackground sensitivity analysis finished!\n")
