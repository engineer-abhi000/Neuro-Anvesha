package org.neuroanvesha.patient;

import org.junit.jupiter.api.Test;
import org.neuroanvesha.api.ApiException;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.servlet.MockMvc;
import java.time.Instant;
import java.util.UUID;
import static org.mockito.BDDMockito.given;
import static org.mockito.ArgumentMatchers.any;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.*;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

@WebMvcTest(PatientController.class)
class PatientControllerTest {
    @Autowired MockMvc mvc;
    @MockitoBean PatientService service;

    @Test void rejectsMalformedPatientIdentifierWithValidationEnvelope() throws Exception {
        mvc.perform(post("/patients").contentType("application/json").content("{\"patientIdentifier\":\"x!\"}"))
            .andExpect(status().isBadRequest()).andExpect(jsonPath("$.error.code").value("VALIDATION_ERROR"))
            .andExpect(jsonPath("$.error.requestId").isNotEmpty());
    }

    @Test void createsValidPatient() throws Exception {
        UUID id=UUID.randomUUID(); given(service.create(any())).willReturn(new PatientResponse(id,"PAT-104",Instant.parse("2026-10-25T10:00:00Z")));
        mvc.perform(post("/patients").contentType("application/json").content("{\"patientIdentifier\":\"PAT-104\"}"))
            .andExpect(status().isOk()).andExpect(jsonPath("$.id").value(id.toString())).andExpect(jsonPath("$.patientIdentifier").value("PAT-104"));
    }

    @Test void publicApiPatientPathMapsToControllerOnce() throws Exception {
        UUID id=UUID.randomUUID();
        given(service.create(any())).willReturn(new PatientResponse(id,"PAT-API-1",Instant.parse("2026-10-25T10:00:00Z")));
        mvc.perform(post("/api/v1/patients").contextPath("/api/v1").servletPath("/patients")
                .contentType("application/json").content("{\"patientIdentifier\":\"PAT-API-1\"}"))
            .andExpect(status().isOk()).andExpect(jsonPath("$.id").value(id.toString()))
            .andExpect(jsonPath("$.patientIdentifier").value("PAT-API-1"));
    }

    @Test void returnsNotFoundEnvelopeForUnknownPatient() throws Exception {
        given(service.get(any())).willThrow(ApiException.notFound("Patient record was not found."));
        mvc.perform(get("/patients/"+UUID.randomUUID())).andExpect(status().isNotFound())
            .andExpect(jsonPath("$.error.code").value("NOT_FOUND"));
    }
}
