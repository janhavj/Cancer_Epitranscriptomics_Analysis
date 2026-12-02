required <- c(
    "clusterProfiler", "org.Hs.eg.db",
    "AnnotationDbi", "GO.db",
    "ReactomePA", "reactome.db",
    "ggplot2", "data.table"
)

missing <- required[
    !vapply(required, requireNamespace,
            logical(1), quietly = TRUE)
]

if (length(missing) > 0) {
    stop("Missing packages: ",
         paste(missing, collapse = ", "))
}

suppressPackageStartupMessages({
    library(clusterProfiler)
    library(org.Hs.eg.db)
    library(AnnotationDbi)
    library(ReactomePA)
    library(ggplot2)
    library(data.table)
})

outdir <- "results/enrichment"
figdir <- "figures/enrichment"

for (sub in c("mapping", "gene_sets",
              "GO", "KEGG", "Reactome")) {
    dir.create(
        file.path(outdir, sub),
        recursive = TRUE,
        showWarnings = FALSE
    )
}

for (sub in c("GO", "KEGG", "Reactome", "summary")) {
    dir.create(
        file.path(figdir, sub),
        recursive = TRUE,
        showWarnings = FALSE
    )
}

d <- fread(
    "results/integration/multiomics/integrated_gene_evidence.tsv"
)

stopifnot(!anyDuplicated(d$gene_id))

cat("\n============================================\n")
cat("FUNCTIONAL ENRICHMENT ANALYSIS\n")
cat("============================================\n")

cat("Integrated genes:", nrow(d), "\n")

# ------------------------------------------------
# 1. Ensembl-to-Entrez mapping
# ------------------------------------------------

valid <- intersect(
    d$gene_id,
    keys(org.Hs.eg.db, keytype = "ENSEMBL")
)

mapping <- as.data.table(
    AnnotationDbi::select(
        org.Hs.eg.db,
        keys = valid,
        columns = c("ENTREZID", "SYMBOL"),
        keytype = "ENSEMBL"
    )
)

mapping <- mapping[!is.na(ENTREZID)]

pairs <- unique(
    mapping[, .(ENSEMBL, ENTREZID)]
)

multiplicity <- pairs[
    , .(n_entrez = uniqueN(ENTREZID)),
    by = ENSEMBL
]

unambiguous <- multiplicity[
    n_entrez == 1, ENSEMBL
]

clean_mapping <- pairs[
    ENSEMBL %in% unambiguous
]

fwrite(
    mapping,
    file.path(outdir, "mapping/full_mapping.tsv"),
    sep = "\t"
)

fwrite(
    clean_mapping,
    file.path(outdir, "mapping/unambiguous_mapping.tsv"),
    sep = "\t"
)

fwrite(
    multiplicity[n_entrez > 1],
    file.path(outdir, "mapping/ambiguous_mappings.tsv"),
    sep = "\t"
)

cat("Mapped Ensembl IDs:", uniqueN(pairs$ENSEMBL), "\n")
cat("Unambiguous IDs:", nrow(clean_mapping), "\n")
cat("Unique Entrez IDs:",
    uniqueN(clean_mapping$ENTREZID), "\n")

map_ids <- function(ids) {
    unique(as.character(
        clean_mapping[
            ENSEMBL %in% ids, ENTREZID
        ]
    ))
}

# ------------------------------------------------
# 2. Define gene sets and appropriate backgrounds
# ------------------------------------------------

gene_sets <- list(

    NSUN2_DEGs = list(
        genes = d[NSUN2_DEG == TRUE, gene_id],
        background = d[
            NSUN2_FDR_available == TRUE, gene_id
        ]
    ),

    P95H_DEGs = list(
        genes = d[P95H_DEG == TRUE, gene_id],
        background = d[
            P95H_FDR_available == TRUE, gene_id
        ]
    ),

    Concordant_DEGs = list(
        genes = d[concordant_DEG == TRUE, gene_id],
        background = d[
            NSUN2_FDR_available == TRUE &
            P95H_FDR_available == TRUE, gene_id
        ]
    ),

    Shared_binding_loss = list(
        genes = d[Shared_loss > 0, gene_id],
        background = d[
            total_control_regions > 0, gene_id
        ]
    ),

    Binding_clinical = list(
        genes = d[
            Shared_loss > 0 &
            clinical_sites > 0, gene_id
        ],
        background = d[
            total_control_regions > 0, gene_id
        ]
    ),

    Recurrent_clinical = list(
        genes = d[recurrent_sites > 0, gene_id],
        background = d[
            clinical_sites > 0, gene_id
        ]
    )
)

mapping_summary <- list()
mapped_sets <- list()

for (nm in names(gene_sets)) {

    g <- unique(gene_sets[[nm]]$genes)
    bg <- unique(gene_sets[[nm]]$background)

    stopifnot(all(g %in% bg))

    g_entrez <- map_ids(g)
    bg_entrez <- map_ids(bg)

    g_entrez <- intersect(g_entrez, bg_entrez)

    mapped_sets[[nm]] <- list(
        genes = g_entrez,
        background = bg_entrez
    )

    mapping_summary[[nm]] <- data.table(
        gene_set = nm,
        original_genes = length(g),
        mapped_ensembl_genes = sum(
            g %in% clean_mapping$ENSEMBL
        ),
        unique_entrez_genes = length(g_entrez),
        original_background = length(bg),
        mapped_background = length(bg_entrez),
        mapping_pct = 100 * sum(
            g %in% clean_mapping$ENSEMBL
        ) / length(g)
    )

    fwrite(
        data.table(ENSEMBL = g),
        file.path(
            outdir, "gene_sets",
            paste0(nm, "_ensembl.tsv")
        ),
        sep = "\t"
    )

    fwrite(
        data.table(ENTREZID = g_entrez),
        file.path(
            outdir, "gene_sets",
            paste0(nm, "_entrez.tsv")
        ),
        sep = "\t"
    )

    fwrite(
        data.table(ENTREZID = bg_entrez),
        file.path(
            outdir, "gene_sets",
            paste0(nm, "_background.tsv")
        ),
        sep = "\t"
    )
}

mapping_summary <- rbindlist(mapping_summary)

fwrite(
    mapping_summary,
    file.path(outdir, "mapping/gene_set_mapping_summary.csv")
)

cat("\nGENE SET MAPPING SUMMARY\n")
print(mapping_summary)

# ------------------------------------------------
# 3. Enrichment result handling
# ------------------------------------------------

summary_rows <- list()
errors <- list()

save_enrichment <- function(
    result, gene_set, database, folder
) {

    prefix <- paste(gene_set, database, sep = "_")

    tab <- if (is.null(result)) {
        data.frame()
    } else {
        as.data.frame(result)
    }

    sig <- tab

    if (nrow(tab) > 0) {
        sig <- tab[
            !is.na(tab$p.adjust) &
            tab$p.adjust < 0.05, ,
            drop = FALSE
        ]
    }

    fwrite(
        as.data.table(tab),
        file.path(
            outdir, folder,
            paste0(prefix, "_all.csv")
        )
    )

    fwrite(
        as.data.table(sig),
        file.path(
            outdir, folder,
            paste0(prefix, "_significant.csv")
        )
    )

    summary_rows[[length(summary_rows) + 1]] <<-
        data.table(
            gene_set = gene_set,
            database = database,
            returned_terms = nrow(tab),
            significant_terms = nrow(sig),
            status = "Completed"
        )

    cat(
        gene_set, database,
        "| Returned:", nrow(tab),
        "| FDR < 0.05:", nrow(sig), "\n"
    )

    if (nrow(sig) == 0) {
        return(invisible(NULL))
    }

    top <- head(
        sig[order(sig$p.adjust), ],
        15
    )

    top$GeneRatioNumeric <- vapply(
        strsplit(as.character(top$GeneRatio), "/"),
        function(x) {
            as.numeric(x[1]) / as.numeric(x[2])
        },
        numeric(1)
    )

    top$Description <- factor(
        top$Description,
        levels = rev(unique(top$Description))
    )

    top$FDR_score <- -log10(
        pmax(top$p.adjust, 1e-300)
    )

    p <- ggplot(
        top,
        aes(
            x = GeneRatioNumeric,
            y = Description,
            size = Count,
            colour = FDR_score
        )
    ) +
        geom_point() +
        scale_colour_gradient(
            low = "#4575B4",
            high = "#D73027"
        ) +
        labs(
            title = paste(gene_set, database),
            x = "Gene ratio",
            y = NULL,
            colour = "-log10(FDR)",
            size = "Gene count"
        ) +
        theme_bw(base_size = 11) +
        theme(
            plot.title = element_text(
                face = "bold", size = 12
            ),
            axis.text.y = element_text(size = 9)
        )

    ggsave(
        file.path(
            figdir, folder,
            paste0(prefix, "_dotplot.png")
        ),
        p,
        width = 12,
        height = 7,
        dpi = 300
    )
}

run_safe <- function(
    expression, gene_set, database, folder
) {
    tryCatch({

        result <- force(expression)

        save_enrichment(
            result, gene_set, database, folder
        )

    }, error = function(e) {

        errors[[length(errors) + 1]] <<-
            data.table(
                gene_set = gene_set,
                database = database,
                error = conditionMessage(e)
            )

        summary_rows[[length(summary_rows) + 1]] <<-
            data.table(
                gene_set = gene_set,
                database = database,
                returned_terms = NA_integer_,
                significant_terms = NA_integer_,
                status = "Failed"
            )

        cat(
            "ERROR:", gene_set, database,
            conditionMessage(e), "\n"
        )
    })
}

# ------------------------------------------------
# 4. Run GO, KEGG and Reactome enrichment
# ------------------------------------------------

for (nm in names(mapped_sets)) {

    genes <- mapped_sets[[nm]]$genes
    bg <- mapped_sets[[nm]]$background

    cat("\n============================================\n")
    cat("GENE SET:", nm, "\n")
    cat("Foreground:", length(genes), "\n")
    cat("Background:", length(bg), "\n")
    cat("============================================\n")

    for (ontology in c("BP", "MF", "CC")) {

        run_safe(
            enrichGO(
                gene = genes,
                universe = bg,
                OrgDb = org.Hs.eg.db,
                keyType = "ENTREZID",
                ont = ontology,
                pAdjustMethod = "BH",
                pvalueCutoff = 1,
                qvalueCutoff = 1,
                minGSSize = 10,
                maxGSSize = 500,
                readable = TRUE
            ),
            nm,
            paste0("GO_", ontology),
            "GO"
        )
    }

    run_safe(
        enrichKEGG(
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
        nm,
        "KEGG",
        "KEGG"
    )

    run_safe(
        ReactomePA::enrichPathway(
            gene = genes,
            universe = bg,
            organism = "human",
            pAdjustMethod = "BH",
            pvalueCutoff = 1,
            qvalueCutoff = 1,
            minGSSize = 10,
            maxGSSize = 500,
            readable = TRUE
        ),
        nm,
        "Reactome",
        "Reactome"
    )
}

# ------------------------------------------------
# 5. Final summary and reproducibility
# ------------------------------------------------

summary <- rbindlist(summary_rows)

fwrite(
    summary,
    file.path(outdir, "enrichment_summary.csv")
)

if (length(errors) > 0) {
    fwrite(
        rbindlist(errors),
        file.path(outdir, "enrichment_errors.csv")
    )
} else {
    fwrite(
        data.table(
            gene_set = character(),
            database = character(),
            error = character()
        ),
        file.path(outdir, "enrichment_errors.csv")
    )
}

cat("\n============================================\n")
cat("FINAL ENRICHMENT SUMMARY\n")
cat("============================================\n")

print(summary)

cat("\nTotal analyses:", nrow(summary), "\n")
cat("Completed:", sum(summary$status == "Completed"), "\n")
cat("Failed:", sum(summary$status == "Failed"), "\n")

plot_data <- summary[status == "Completed"]

if (nrow(plot_data) > 0) {

    p <- ggplot(
        plot_data,
        aes(
            x = database,
            y = gene_set,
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
            title = "Functional enrichment across evidence layers",
            x = NULL,
            y = NULL,
            fill = "Significant terms"
        ) +
        theme_minimal(base_size = 12)

    ggsave(
        file.path(
            figdir, "summary",
            "01_enrichment_summary.png"
        ),
        p,
        width = 10,
        height = 6,
        dpi = 300
    )
}

capture.output(
    sessionInfo(),
    file = file.path(outdir, "R_session_info.txt")
)

cat("\nFunctional enrichment pipeline finished!\n")
