import sqlite3
import pandas as pd

users = pd.DataFrame({
    "user_id": list((1, 2, 3, 4)),
    "country": ["BY", "PL", "BY", "DE"],
    "plan": ["free", "pro", "pro", "free"]
})

logs_day1 = pd.DataFrame({
    "log_id": list((101, 102, 103)),
    "uid": list((1, 2, 1)),
    "model": ["llama-3", "gpt-4", "qwen"],
    "tokens": list((150, 500, 320))
})

logs_day2 = pd.DataFrame({
    "log_id": list((104, 105, 106)),
    "uid": list((3, 99, 2)),  # обрати внимание на uid=99, которого нет в users!
    "model": ["gpt-4", "qwen", "llama-3"],
    "tokens": list((610, 210, 400))
})

all_logs = pd.concat([logs_day1, logs_day2], ignore_index=True)
print(all_logs)

left_join = pd.merge(all_logs, users, how='left', left_on='uid', right_on='user_id')
print(left_join)

left_join['country'] = left_join["country"].fillna('UNKNOWN')
print(left_join)

df_encoded = pd.get_dummies(left_join, columns=['model'], dtype=int)
print(df_encoded)

conn = sqlite3.connect(':memory:')
users.to_sql(name='sql_users', con=conn, index=False)
all_logs.to_sql(name='sql_all_logs', con=conn, index=False)
result = pd.read_sql_query('''select COALESCE(u.country, 'UNKNOWN') as country, count(log_id) as q_count, sum(tokens) as tokens_sum
                  from sql_all_logs al left join sql_users u on al.uid = u.user_id
                  group by u.country
                  having sum(tokens) > 500
                  order by tokens_sum desc''', con=conn)
conn.close()
print(result)
