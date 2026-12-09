-- Đổi 'M0001.wav' (2 chỗ) thành file muốn tìm, rồi bấm F5 trong Query Tool.
-- Top 5 file giống nhất với một file, tính cosine ngay trong PostgreSQL
WITH q AS (
    SELECT d.vec_z, d.do_dai_z FROM dac_trung d JOIN file_am_thanh f USING (ma_file)
    WHERE f.ten_file = 'M0001.wav'
)
SELECT f.ten_file, f.ma_nguoi,
       ROUND((SUM(a.x * b.x) / (q.do_dai_z * d.do_dai_z))::numeric, 4) AS cosine
FROM q, dac_trung d
JOIN file_am_thanh f USING (ma_file)
CROSS JOIN LATERAL unnest(d.vec_z) WITH ORDINALITY AS a(x, i)
JOIN LATERAL unnest(q.vec_z) WITH ORDINALITY AS b(x, i) ON a.i = b.i
WHERE f.vai_tro = 'csdl' AND f.ten_file <> 'M0001.wav'
GROUP BY f.ten_file, f.ma_nguoi, q.do_dai_z, d.do_dai_z
ORDER BY cosine DESC
LIMIT 5;
