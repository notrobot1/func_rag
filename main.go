package main

import (
	"bufio"
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"

	goqwen "github.com/notrobot1/goqwen/goqwen"
	"github.com/notrobot1/raglib"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "использование: rag <каталог с .md файлами> [путь к БД]")
		os.Exit(1)
	}
	docsDir := os.Args[1]
	dbPath := "rag.vec"
	if len(os.Args) >= 3 {
		dbPath = os.Args[2]
	}

	ctx := context.Background()

	// HF_TOKEN нужен только для загрузки Qwen3-Reranker (gated-модель).
	// Без токена reranker пропускается — поиск работает только на векторах.
	hfToken := os.Getenv("HF_TOKEN")
	var dlOpts *goqwen.DownloadOptions
	if hfToken != "" {
		dlOpts = &goqwen.DownloadOptions{Token: hfToken}
	}

	// --- Загрузка моделей ---

	fmt.Println("загрузка embedding-модели...")
	embPath, err := goqwen.Models.Download(ctx, goqwen.Qwen3Embd_4B, goqwen.Q4KM, nil)
	if err != nil {
		log.Fatal(err)
	}
	embedder, err := goqwen.Load(embPath, nil)
	if err != nil {
		log.Fatal(err)
	}
	defer embedder.Close()

	var reranker *goqwen.Model
	//if hfToken != "" {
	fmt.Println("загрузка reranker-модели...")
	rPath, err := goqwen.Models.Download(ctx, goqwen.Qwen3Rerank_4B, goqwen.Q4KM, dlOpts)
	if err != nil {
		log.Printf("reranker недоступен (%v), продолжаем без него", err)
	} else {
		reranker, err = goqwen.Load(rPath, nil)
		if err != nil {
			log.Printf("reranker не загрузился (%v), продолжаем без него", err)
		} else {
			defer reranker.Close()
		}
	}
	// } else {
	// 	fmt.Println("HF_TOKEN не задан — reranker отключён (только векторный поиск)")
	// }

	// --- Открываем хранилище ---

	store, err := raglib.Open(ctx, dbPath, embedder, reranker, nil)
	if err != nil {
		log.Fatal(err)
	}
	defer store.Close()

	// --- Индексируем все .md файлы в каталоге (рекурсивно) ---

	indexed := 0
	err = filepath.WalkDir(docsDir, func(path string, d os.DirEntry, werr error) error {
		if werr != nil {
			log.Printf("  пропуск %s: %v", path, werr)
			return nil
		}
		if d.IsDir() || !strings.EqualFold(filepath.Ext(d.Name()), ".md") {
			return nil
		}
		rel, _ := filepath.Rel(docsDir, path)
		fmt.Printf("  индексирование %s...\n", rel)
		if err := store.IndexFile(ctx, path); err != nil {
			log.Printf("  ошибка: %v", err)
		} else {
			indexed++
		}
		return nil
	})
	if err != nil {
		log.Fatalf("ошибка обхода каталога %q: %v", docsDir, err)
	}
	fmt.Printf("готово: %d файлов проиндексировано (повторные запуски пропустят неизменённые)\n\n", indexed)

	// --- Интерактивный поиск ---

	scanner := bufio.NewScanner(os.Stdin)
	fmt.Println("введите запрос (пустая строка — выход):")
	for {
		fmt.Print("> ")
		if !scanner.Scan() {
			break
		}
		query := strings.TrimSpace(scanner.Text())
		if query == "" {
			break
		}

		results, err := store.Search(ctx, query, 3)
		if err != nil {
			fmt.Println("ошибка поиска:", err)
			continue
		}
		if len(results) == 0 {
			fmt.Println("ничего не найдено")
			continue
		}

		fmt.Println()
		for i, r := range results {
			source := filepath.Base(r.Source)
			section := r.Section
			if section != "" {
				section = " › " + section
			}
			fmt.Printf("─── %d. [%.4f] %s%s\n%s\n\n", i+1, r.Score, source, section, r.Text)
		}
	}
}
