library(tidyverse)
library(tidytext)
library(KoNLP)
library(widyr)
library(ggraph)
library(igraph)
library(tidygraph)
library(textTinyR)
library(dplyr)
library(tm)
useNIADic()

# 데이터 불러오기
booktube <- read_csv('/Users/shardone/Desktop/SW/BOAZ/1차 미니 프로젝트/공모전/2:28/youtube_book_with_titles.csv',     # csv 데이터 읽어오기
                     col_names = TRUE,                       
                     locale=locale('ko', encoding='utf-8'), # 한글 인코딩처리
                     na=".")


# 추천 포인트 키워드 토큰화
booktube_recommend_words <- booktube %>%
  select('유튜브 영상 링크', '추천 독자', '내게 생길 변화', '책 제목', '추천 포인트 키워드') %>%
  unnest_tokens(input = '추천 포인트 키워드',
                output = recommend_word,
                token = "words")

# 감상 포인트 키워드 토큰화
booktube_review_words <- booktube %>%
  select('유튜브 영상 링크', '추천 독자', '내게 생길 변화', '책 제목', '감상 포인트 키워드') %>%
  unnest_tokens(input = '감상 포인트 키워드',
                output = review_word,
                token = "words")


# 추천 포인트 키워드 동시출현빈도 계산하기
booktube_recommend_words_pairs <- booktube_recommend_words %>% 
  group_by('recommend_word') %>% 
  ungroup() %>% 
  pairwise_count(item = 'recommend_word',
                 feature = '유튜브 영상 링크',
                 sort =TRUE)

booktube_recommend_words_pairs

# 감상 포인트 키워드 동시출현빈도 계산하기

booktube_review_words_pairs <- booktube_review_words %>% 
  group_by('review_word') %>% 
  ungroup() %>% 
  pairwise_count(item = 'review_word',
                 feature = '유튜브 영상 링크',
                 sort =TRUE)

booktube_review_words_pairs

# csv 파일로 저장하기 
as_tibble(booktube_recommend_words_pairs) %>%
  arrange(desc(n)) %>%
  write_excel_csv("북튜브_추천포인트키워드_동시출현빈도.csv")

as_tibble(booktube_review_words_pairs) %>%
  arrange(desc(n)) %>%
  write_excel_csv("북튜브_감상포인트키워드_동시출현빈도.csv")

write.csv(booktube_recommend_words, "북튜브_추천포인트키워드_도서별단어분리.csv", row.names = FALSE)
write.csv(booktube_review_words, "북튜브_감상포인트키워드_도서별단어분리.csv", row.names = FALSE)
