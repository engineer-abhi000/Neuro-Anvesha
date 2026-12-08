
package org.neuroanvesha.analysis;

import java.nio.file.Path;
import java.util.Map;
import java.util.UUID;

import org.neuroanvesha.scan.MriStorageService;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.FileSystemResource;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestTemplate;
import org.springframework.jdbc.core.JdbcTemplate;

@Component
class HttpAnalysisProvider implements AnalysisProvider {

    private final JdbcTemplate jdbc;
    private final MriStorageService storage;
    private final RestTemplate restTemplate = new RestTemplate();
    private final String aiBaseUrl;

    HttpAnalysisProvider(
            JdbcTemplate jdbc,
            MriStorageService storage,
            @Value("${neuroanvesha.ai.base-url:http://127.0.0.1:8000}") String aiBaseUrl) {
        this.jdbc = jdbc;
        this.storage = storage;
        this.aiBaseUrl = aiBaseUrl;
    }

    @Override
    public PredictionResponse classify(UUID scanId, UUID modelVersionId) {
        Map<String, Object> scan = jdbc.queryForMap(
            "SELECT storage_key, mime_type FROM mri_scans WHERE id = ?", scanId);

        String architecture = jdbc.queryForObject(
            "SELECT architecture FROM model_versions WHERE id = ? AND status = 'active'",
            String.class, modelVersionId);

        if (!"image/jpeg".equals(scan.get("mime_type"))
                && !"image/png".equals(scan.get("mime_type"))) {
            throw new IllegalArgumentException(
                "AI inference currently supports JPEG and PNG images only.");
        }

        Path imagePath = storage.resolve((String) scan.get("storage_key"));

        HttpHeaders fileHeaders = new HttpHeaders();
        fileHeaders.setContentType(MediaType.parseMediaType((String) scan.get("mime_type")));

        HttpEntity<FileSystemResource> filePart =
            new HttpEntity<>(new FileSystemResource(imagePath), fileHeaders);

        MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
        body.add("file", filePart);

        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.MULTIPART_FORM_DATA);

        try {
            Map<?, ?> result = restTemplate.postForObject(
                aiBaseUrl + "/api/v1/predict/" + architecture,
                new HttpEntity<>(body, headers),
                Map.class);

            if (result == null) {
                throw new IllegalStateException("AI service returned an empty response.");
            }

            String predictedClass = (String) result.get("predictedClass");
            Number confidence = (Number) result.get("confidence");
            java.util.List<?> rawScores = (java.util.List<?>) result.get("classScores");

            java.util.List<ClassScore> scores = rawScores.stream().map(item -> {
                Map<?, ?> score = (Map<?, ?>) item;
                return new ClassScore(
                    (String) score.get("class"),
                    ((Number) score.get("score")).doubleValue());
            }).toList();

            return new PredictionResponse(
                predictedClass, confidence.doubleValue(), scores);

        } catch (RestClientException ex) {
            throw new IllegalStateException(
                "Could not communicate with the AI inference service.", ex);
        }
    }
}
