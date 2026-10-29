package org.neuroanvesha.experiment;

import org.junit.jupiter.api.Test;
import org.neuroanvesha.api.ApiException;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.servlet.MockMvc;
import java.util.UUID;
import static org.mockito.BDDMockito.given;
import static org.mockito.ArgumentMatchers.any;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.*;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

@WebMvcTest(ExperimentController.class)
class ExperimentControllerTest {
    @Autowired MockMvc mvc;
    @MockitoBean ExperimentService service;

    @Test void rejectsUnknownExperimentProvenance() throws Exception {
        mvc.perform(post("/experiments").contentType("application/json").content("{\"name\":\"trial\",\"status\":\"completed\",\"datasetReference\":\"dataset-v1\",\"resultType\":\"guess\"}"))
            .andExpect(status().isBadRequest()).andExpect(jsonPath("$.error.code").value("VALIDATION_ERROR"));
    }

    @Test void returnsNormalizedNotFoundError() throws Exception {
        given(service.get(any())).willThrow(ApiException.notFound("Experiment was not found."));
        mvc.perform(get("/experiments/" + UUID.randomUUID())).andExpect(status().isNotFound())
            .andExpect(jsonPath("$.error.code").value("NOT_FOUND"))
            .andExpect(jsonPath("$.error.message").value("Experiment was not found."));
    }

    @Test void preventsUntrustedClientsFromMarkingResultsVerified() throws Exception {
        given(service.create(any())).willThrow(ApiException.forbidden("Verified experiment records can only be written by a trusted evaluation pipeline."));
        mvc.perform(post("/experiments").contentType("application/json").content("{\"name\":\"trial\",\"status\":\"running\",\"datasetReference\":\"dataset-v1\",\"resultType\":\"verified\"}"))
            .andExpect(status().isForbidden()).andExpect(jsonPath("$.error.code").value("FORBIDDEN"));
    }
}
